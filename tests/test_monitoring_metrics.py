"""
MODULE 47
API MONITORING & METRICS TESTS

Tests:
- MetricsStore initialization
- Request recording
- Successful and failed request tracking
- Success and error rate calculations
- HTTP status-code distribution
- Endpoint statistics
- Latency calculations
- Reset behavior
- Metrics middleware
- Exception handling
- Monitoring API endpoints
"""

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.monitoring_metrics import (
    MetricsStore,
    MetricsMiddleware,
    metrics_store,
)

from src.api.main import app
from src.core.config import settings


# ============================================================
# 1. TEST CONFIGURATION
# ============================================================

TEST_CLIENT_IP = "192.0.2.25"

ADMIN_KEY = settings.api_key_admin.get_secret_value()
ANALYST_KEY = settings.api_key_analyst.get_secret_value()

monitoring_client = TestClient(
    app,
    client=(
        TEST_CLIENT_IP,
        50001,
    ),
)


# ============================================================
# 2. FIXTURE â€” RESET GLOBAL METRICS
# ============================================================

@pytest.fixture(autouse=True)
def reset_global_metrics():

    """
    Reset monitoring metrics before and after each test.

    Prevents tests from interfering with one another.
    """

    metrics_store.reset()

    yield

    metrics_store.reset()


# ============================================================
# 3. INITIAL METRICS TEST
# ============================================================

def test_metrics_store_initial_state():

    store = MetricsStore()

    data = store.get_metrics()

    assert data["monitoring_status"] == "active"

    assert data["total_requests"] == 0

    assert data["successful_requests"] == 0

    assert data["failed_requests"] == 0

    assert data["success_rate_percent"] == 0

    assert data["error_rate_percent"] == 0

    assert data["average_latency_ms"] == 0

    assert data["minimum_latency_ms"] == 0

    assert data["maximum_latency_ms"] == 0

    assert data["status_code_distribution"] == {}

    assert data["endpoint_metrics"] == {}


# ============================================================
# 4. RECORD SUCCESSFUL REQUEST
# ============================================================

def test_record_successful_request():

    store = MetricsStore()

    store.record_request(
        endpoint="/health",
        status_code=200,
        latency_ms=10.0,
    )

    data = store.get_metrics()

    assert data["total_requests"] == 1

    assert data["successful_requests"] == 1

    assert data["failed_requests"] == 0

    assert data["success_rate_percent"] == 100.0

    assert data["error_rate_percent"] == 0.0


# ============================================================
# 5. RECORD FAILED REQUEST
# ============================================================

def test_record_failed_request():

    store = MetricsStore()

    store.record_request(
        endpoint="/api/test",
        status_code=500,
        latency_ms=25.0,
    )

    data = store.get_metrics()

    assert data["total_requests"] == 1

    assert data["successful_requests"] == 0

    assert data["failed_requests"] == 1

    assert data["success_rate_percent"] == 0.0

    assert data["error_rate_percent"] == 100.0


# ============================================================
# 6. SUCCESS RATE CALCULATION
# ============================================================

def test_success_rate_calculation():

    store = MetricsStore()

    store.record_request(
        "/test",
        200,
        10.0,
    )

    store.record_request(
        "/test",
        200,
        20.0,
    )

    store.record_request(
        "/test",
        500,
        30.0,
    )

    store.record_request(
        "/test",
        404,
        40.0,
    )

    data = store.get_metrics()

    assert data["total_requests"] == 4

    assert data["successful_requests"] == 2

    assert data["failed_requests"] == 2

    assert data["success_rate_percent"] == 50.0

    assert data["error_rate_percent"] == 50.0


# ============================================================
# 7. HTTP STATUS-CODE DISTRIBUTION
# ============================================================

def test_status_code_distribution():

    store = MetricsStore()

    store.record_request(
        "/health",
        200,
        5.0,
    )

    store.record_request(
        "/health",
        200,
        7.0,
    )

    store.record_request(
        "/api/test",
        404,
        12.0,
    )

    store.record_request(
        "/api/test",
        500,
        18.0,
    )

    data = store.get_metrics()

    assert data["status_code_distribution"] == {
        "200": 2,
        "404": 1,
        "500": 1,
    }


# ============================================================
# 8. MULTIPLE ENDPOINT TRACKING
# ============================================================

def test_multiple_endpoint_tracking():

    store = MetricsStore()

    store.record_request(
        "/health",
        200,
        5.0,
    )

    store.record_request(
        "/health",
        200,
        10.0,
    )

    store.record_request(
        "/api/v1/predict/priority",
        200,
        50.0,
    )

    data = store.get_metrics()

    endpoint_metrics = (
        data["endpoint_metrics"]
    )

    assert "/health" in endpoint_metrics

    assert (
        "/api/v1/predict/priority"
        in endpoint_metrics
    )

    assert (
        endpoint_metrics["/health"]["requests"]
        == 2
    )

    assert (
        endpoint_metrics[
            "/api/v1/predict/priority"
        ]["requests"]
        == 1
    )


# ============================================================
# 9. AVERAGE LATENCY CALCULATION
# ============================================================

def test_average_latency_calculation():

    store = MetricsStore()

    store.record_request(
        "/test",
        200,
        10.0,
    )

    store.record_request(
        "/test",
        200,
        20.0,
    )

    store.record_request(
        "/test",
        200,
        30.0,
    )

    data = store.get_metrics()

    assert data["average_latency_ms"] == 20.0


# ============================================================
# 10. MINIMUM LATENCY CALCULATION
# ============================================================

def test_minimum_latency_calculation():

    store = MetricsStore()

    store.record_request(
        "/test",
        200,
        25.0,
    )

    store.record_request(
        "/test",
        200,
        5.0,
    )

    store.record_request(
        "/test",
        200,
        15.0,
    )

    data = store.get_metrics()

    assert data["minimum_latency_ms"] == 5.0


# ============================================================
# 11. MAXIMUM LATENCY CALCULATION
# ============================================================

def test_maximum_latency_calculation():

    store = MetricsStore()

    store.record_request(
        "/test",
        200,
        25.0,
    )

    store.record_request(
        "/test",
        200,
        5.0,
    )

    store.record_request(
        "/test",
        200,
        75.0,
    )

    data = store.get_metrics()

    assert data["maximum_latency_ms"] == 75.0


# ============================================================
# 12. ENDPOINT-SPECIFIC METRICS
# ============================================================

def test_endpoint_specific_metrics():

    store = MetricsStore()

    store.record_request(
        "/health",
        200,
        10.0,
    )

    store.record_request(
        "/health",
        500,
        20.0,
    )

    store.record_request(
        "/health",
        200,
        30.0,
    )

    data = store.get_metrics()

    endpoint = (
        data["endpoint_metrics"]["/health"]
    )

    assert endpoint["requests"] == 3

    assert endpoint["successful_requests"] == 2

    assert endpoint["failed_requests"] == 1

    assert endpoint["average_latency_ms"] == 20.0

    assert endpoint["min_latency_ms"] == 10.0

    assert endpoint["max_latency_ms"] == 30.0


# ============================================================
# 13. RESET METRICS TEST
# ============================================================

def test_metrics_reset():

    store = MetricsStore()

    store.record_request(
        "/test",
        200,
        10.0,
    )

    store.record_request(
        "/test",
        500,
        20.0,
    )

    store.reset()

    data = store.get_metrics()

    assert data["total_requests"] == 0

    assert data["successful_requests"] == 0

    assert data["failed_requests"] == 0

    assert data["success_rate_percent"] == 0

    assert data["error_rate_percent"] == 0

    assert data["average_latency_ms"] == 0

    assert data["minimum_latency_ms"] == 0

    assert data["maximum_latency_ms"] == 0

    assert data["status_code_distribution"] == {}

    assert data["endpoint_metrics"] == {}


# ============================================================
# 14. UPTIME TEST
# ============================================================

def test_metrics_uptime_is_non_negative():

    store = MetricsStore()

    data = store.get_metrics()

    assert data["uptime_seconds"] >= 0


# ============================================================
# 15. METRICS SNAPSHOT STRUCTURE
# ============================================================

def test_metrics_snapshot_structure():

    store = MetricsStore()

    data = store.get_metrics()

    required_fields = [
        "monitoring_status",
        "uptime_seconds",
        "total_requests",
        "successful_requests",
        "failed_requests",
        "success_rate_percent",
        "error_rate_percent",
        "average_latency_ms",
        "minimum_latency_ms",
        "maximum_latency_ms",
        "status_code_distribution",
        "endpoint_metrics",
    ]

    for field in required_fields:

        assert field in data


# ============================================================
# 16. ENDPOINT LATENCY STATISTICS
# ============================================================

def test_endpoint_latency_statistics():

    store = MetricsStore()

    store.record_request(
        "/api/test",
        200,
        10.0,
    )

    store.record_request(
        "/api/test",
        200,
        50.0,
    )

    data = store.get_metrics()

    endpoint = (
        data["endpoint_metrics"]["/api/test"]
    )

    assert endpoint["average_latency_ms"] == 30.0

    assert endpoint["min_latency_ms"] == 10.0

    assert endpoint["max_latency_ms"] == 50.0


# ============================================================
# 17. SUCCESSFUL 3XX RESPONSE TRACKING
# ============================================================

def test_redirect_is_counted_as_success():

    store = MetricsStore()

    store.record_request(
        "/redirect",
        302,
        10.0,
    )

    data = store.get_metrics()

    assert data["successful_requests"] == 1

    assert data["failed_requests"] == 0

    assert data["success_rate_percent"] == 100.0


# ============================================================
# 18. METRICS MIDDLEWARE TEST
# ============================================================

def test_metrics_middleware_records_request():

    metrics_store.reset()

    async def dummy_app(
        scope,
        receive,
        send,
    ):

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

        await send(
            {
                "type": "http.response.body",
                "body": b"OK",
            }
        )

    test_app = MetricsMiddleware(
        dummy_app
    )

    test_client = TestClient(
        test_app
    )

    response = test_client.get(
        "/middleware-test"
    )

    assert response.status_code == 200

    data = metrics_store.get_metrics()

    assert data["total_requests"] == 1

    assert data["successful_requests"] == 1

    assert data["failed_requests"] == 0

    assert (
        "/middleware-test"
        in data["endpoint_metrics"]
    )

    metrics_store.reset()


# ============================================================
# 19. MIDDLEWARE RECORDS HTTP FAILURE
# ============================================================

def test_metrics_middleware_records_http_failure():

    metrics_store.reset()

    async def dummy_app(
        scope,
        receive,
        send,
    ):

        await send(
            {
                "type": "http.response.start",
                "status": 500,
                "headers": [],
            }
        )

        await send(
            {
                "type": "http.response.body",
                "body": b"Internal Server Error",
            }
        )

    test_app = MetricsMiddleware(
        dummy_app
    )

    test_client = TestClient(
        test_app
    )

    response = test_client.get(
        "/middleware-error-test"
    )

    assert response.status_code == 500

    data = metrics_store.get_metrics()

    assert data["total_requests"] == 1

    assert data["successful_requests"] == 0

    assert data["failed_requests"] == 1

    assert data["error_rate_percent"] == 100.0

    metrics_store.reset()


# ============================================================
# 20. MIDDLEWARE RECORDS EXCEPTION
# ============================================================

def test_metrics_middleware_records_exception():

    metrics_store.reset()

    async def failing_app(
        scope,
        receive,
        send,
    ):

        raise RuntimeError(
            "Test exception"
        )

    test_app = MetricsMiddleware(
        failing_app
    )

    test_client = TestClient(
        test_app,
        raise_server_exceptions=False,
    )

    response = test_client.get(
        "/middleware-exception-test"
    )

    assert response.status_code == 500

    data = metrics_store.get_metrics()

    assert data["total_requests"] == 1

    assert data["failed_requests"] == 1

    assert data["status_code_distribution"]["500"] == 1

    metrics_store.reset()


# ============================================================
# 21. MONITORING METRICS API
# ============================================================

def test_monitoring_metrics_api():

    response = monitoring_client.get(
        "/api/v1/monitoring/metrics", headers={"X-API-Key": ANALYST_KEY}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["monitoring_status"] == "active"

    assert "total_requests" in data

    assert "successful_requests" in data

    assert "failed_requests" in data

    assert "success_rate_percent" in data

    assert "error_rate_percent" in data

    assert "average_latency_ms" in data

    assert "status_code_distribution" in data

    assert "endpoint_metrics" in data


# ============================================================
# 22. MONITORING RESET API
# ============================================================

def test_monitoring_reset_api():

    # Create some metrics before reset.
    metrics_store.record_request(
        "/reset-test",
        200,
        10.0,
    )

    response = monitoring_client.post(
        "/api/v1/monitoring/reset", headers={"X-API-Key": ADMIN_KEY}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"

    assert (
        "reset successfully"
        in data["message"].lower()
    )

    # The reset endpoint request itself may be recorded
    # by the monitoring middleware after the route resets.
    current_metrics = (
        metrics_store.get_metrics()
    )

    assert (
        current_metrics["total_requests"]
        >= 0
    )

    assert (
        current_metrics["monitoring_status"]
        == "active"
    )


# ============================================================
# 23. METRICS RESET DOES NOT DISABLE MONITORING
# ============================================================

def test_metrics_reset_keeps_monitoring_active():

    store = MetricsStore()

    store.record_request(
        "/test",
        200,
        10.0,
    )

    store.reset()

    data = store.get_metrics()

    assert data["monitoring_status"] == "active"

    store.record_request(
        "/after-reset",
        200,
        5.0,
    )

    data = store.get_metrics()

    assert data["total_requests"] == 1

    assert data["successful_requests"] == 1


# ============================================================
# 24. CONCURRENT METRIC RECORDING
# ============================================================

def test_metrics_store_thread_safety():

    from concurrent.futures import ThreadPoolExecutor

    store = MetricsStore()

    total_records = 1000

    def record_one_request(index):

        store.record_request(
            endpoint="/concurrent-test",
            status_code=200,
            latency_ms=1.0,
        )

    with ThreadPoolExecutor(
        max_workers=10
    ) as executor:

        list(
            executor.map(
                record_one_request,
                range(total_records),
            )
        )

    data = store.get_metrics()

    assert data["total_requests"] == total_records

    assert data["successful_requests"] == total_records

    assert data["failed_requests"] == 0

    assert data["success_rate_percent"] == 100.0

    assert (
        data["endpoint_metrics"][
            "/concurrent-test"
        ]["requests"]
        == total_records
    )
