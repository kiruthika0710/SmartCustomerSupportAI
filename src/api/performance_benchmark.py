"""
MODULE 46
API PERFORMANCE TESTING & BENCHMARKING

Measures:
- Average latency
- Median latency
- 95th percentile latency
- Minimum and maximum latency
- HTTP success rate
- HTTP status-code distribution
- Endpoint performance pass/fail

Uses FastAPI TestClient.

Benchmark isolation:
- Dedicated test client IP
- Rate limiting remains enabled
- Rate-limit history reset between endpoint groups
- Warm-up requests excluded from measured metrics

NOTE:
This is a local application benchmark, not a production
load-testing benchmark.
"""

import time
import statistics
import math

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.rate_limiting import REQUEST_HISTORY


# ============================================================
# 1. CONFIGURATION
# ============================================================

ITERATIONS = 20

WARMUP_REQUESTS = 2

PERFORMANCE_THRESHOLD_MS = 1000

REQUIRED_SUCCESS_RATE = 100.0

# Dedicated client IP prevents normal application requests
# from consuming the benchmark's rate-limit allowance.
BENCHMARK_CLIENT_IP = "192.0.2.10"

client = TestClient(
    app,
    client=(
        BENCHMARK_CLIENT_IP,
        50000,
    ),
)


# ============================================================
# 2. API ENDPOINTS
# ============================================================

ENDPOINTS = {
    "Root": "/",
    "Liveness": "/health/live",
    "Health": "/health",
    "API Information": "/api/v1/info",
    "Readiness": "/health/ready",
    "Diagnostics": "/health/diagnostics",
}


# ============================================================
# 3. RATE LIMIT HISTORY RESET
# ============================================================

def reset_benchmark_rate_limit_history():

    """
    Reset in-memory rate-limit history.

    Rate-limiting middleware remains active.
    Only benchmark-client history is reset.
    """

    benchmark_keys = [
        key
        for key in REQUEST_HISTORY
        if key[0] == BENCHMARK_CLIENT_IP
    ]

    for key in benchmark_keys:

        REQUEST_HISTORY.pop(
            key,
            None,
        )


# ============================================================
# 4. SINGLE REQUEST
# ============================================================

def measure_request(endpoint):

    start_time = time.perf_counter()

    try:

        response = client.get(
            endpoint
        )

        status_code = (
            response.status_code
        )

        exception_message = None

    except Exception as error:

        response = None

        status_code = "EXCEPTION"

        exception_message = (
            type(error).__name__
        )

    end_time = time.perf_counter()

    elapsed_ms = (
        end_time - start_time
    ) * 1000

    return (
        response,
        status_code,
        elapsed_ms,
        exception_message,
    )


# ============================================================
# 5. WARM-UP
# ============================================================

def warmup_endpoint(endpoint):

    warmup_results = []

    for request_number in range(
        WARMUP_REQUESTS
    ):

        (
            response,
            status_code,
            elapsed_ms,
            exception_message,
        ) = measure_request(
            endpoint
        )

        warmup_results.append(
            {
                "request_number": (
                    request_number + 1
                ),
                "status_code": status_code,
                "latency_ms": round(
                    elapsed_ms,
                    2,
                ),
                "exception": (
                    exception_message
                ),
            }
        )

    return warmup_results


# ============================================================
# 6. BENCHMARK AN ENDPOINT
# ============================================================

def benchmark_endpoint(
    endpoint,
    iterations=ITERATIONS,
):

    # --------------------------------------------------------
    # RESET ONLY THE BENCHMARK CLIENT'S HISTORY
    # --------------------------------------------------------

    reset_benchmark_rate_limit_history()

    # --------------------------------------------------------
    # WARM-UP REQUESTS
    # --------------------------------------------------------

    warmup_results = warmup_endpoint(
        endpoint
    )

    # --------------------------------------------------------
    # INITIALIZE METRICS
    # --------------------------------------------------------

    response_times = []

    successful_requests = 0

    failed_requests = 0

    status_codes = {}

    exceptions = []

    # --------------------------------------------------------
    # MEASURE REQUESTS
    # --------------------------------------------------------

    for request_number in range(
        iterations
    ):

        (
            response,
            status_code,
            elapsed_ms,
            exception_message,
        ) = measure_request(
            endpoint
        )

        response_times.append(
            elapsed_ms
        )

        # ----------------------------------------------------
        # STATUS CODE DISTRIBUTION
        # ----------------------------------------------------

        status_code_key = str(
            status_code
        )

        status_codes[
            status_code_key
        ] = (
            status_codes.get(
                status_code_key,
                0,
            )
            + 1
        )

        # ----------------------------------------------------
        # HTTP SUCCESS RATE
        # ----------------------------------------------------

        # Benchmark success requires HTTP 2xx.
        if (
            isinstance(
                status_code,
                int,
            )
            and 200 <= status_code < 300
        ):

            successful_requests += 1

        else:

            failed_requests += 1

        # ----------------------------------------------------
        # EXCEPTION TRACKING
        # ----------------------------------------------------

        if exception_message:

            exceptions.append(
                {
                    "request_number": (
                        request_number + 1
                    ),
                    "exception": (
                        exception_message
                    ),
                }
            )

    # ========================================================
    # 7. LATENCY METRICS
    # ========================================================

    sorted_times = sorted(
        response_times
    )

    p95_index = max(
        0,
        math.ceil(
            0.95 * len(sorted_times)
        ) - 1,
    )

    p95_latency = (
        sorted_times[
            p95_index
        ]
    )

    average_latency = (
        statistics.mean(
            response_times
        )
    )

    median_latency = (
        statistics.median(
            response_times
        )
    )

    min_latency = min(
        response_times
    )

    max_latency = max(
        response_times
    )

    success_rate = (
        successful_requests
        / iterations
        * 100
    )

    # ========================================================
    # 8. VALIDATION
    # ========================================================

    success_rate_pass = (
        success_rate
        >= REQUIRED_SUCCESS_RATE
    )

    average_latency_pass = (
        average_latency
        <= PERFORMANCE_THRESHOLD_MS
    )

    p95_latency_pass = (
        p95_latency
        <= PERFORMANCE_THRESHOLD_MS
    )

    endpoint_pass = (
        success_rate_pass
        and average_latency_pass
        and p95_latency_pass
    )

    # ========================================================
    # 9. RETURN RESULTS
    # ========================================================

    return {
        "endpoint": endpoint,
        "iterations": iterations,

        "successful_requests": (
            successful_requests
        ),

        "failed_requests": (
            failed_requests
        ),

        "success_rate": round(
            success_rate,
            2,
        ),

        "average_ms": round(
            average_latency,
            2,
        ),

        "median_ms": round(
            median_latency,
            2,
        ),

        "min_ms": round(
            min_latency,
            2,
        ),

        "max_ms": round(
            max_latency,
            2,
        ),

        "p95_ms": round(
            p95_latency,
            2,
        ),

        "status_codes": (
            status_codes
        ),

        "exceptions": (
            exceptions
        ),

        "warmup_results": (
            warmup_results
        ),

        "success_rate_pass": (
            success_rate_pass
        ),

        "average_latency_pass": (
            average_latency_pass
        ),

        "p95_latency_pass": (
            p95_latency_pass
        ),

        "endpoint_pass": (
            endpoint_pass
        ),
    }


# ============================================================
# 10. RUN BENCHMARK
# ============================================================

def run_benchmark():

    print("=" * 80)

    print(
        "MODULE 46 - API PERFORMANCE BENCHMARK"
    )

    print("=" * 80)

    print(
        f"\nIterations per endpoint: "
        f"{ITERATIONS}"
    )

    print(
        f"Warm-up requests: "
        f"{WARMUP_REQUESTS}"
    )

    print(
        f"Latency threshold: "
        f"{PERFORMANCE_THRESHOLD_MS} ms"
    )

    print(
        f"Required success rate: "
        f"{REQUIRED_SUCCESS_RATE}%"
    )

    print(
        f"Benchmark client IP: "
        f"{BENCHMARK_CLIENT_IP}"
    )

    print(
        "\nRate limiting remains ENABLED."
    )

    print(
        "Benchmark uses isolated client history."
    )

    results = []

    # --------------------------------------------------------
    # BENCHMARK EACH ENDPOINT
    # --------------------------------------------------------

    for name, endpoint in (
        ENDPOINTS.items()
    ):

        print("\n" + "-" * 80)

        print(
            f"Benchmarking: {name}"
        )

        print(
            f"Endpoint: {endpoint}"
        )

        result = benchmark_endpoint(
            endpoint
        )

        results.append(
            result
        )

        # ----------------------------------------------------
        # REQUEST RESULTS
        # ----------------------------------------------------

        print(
            f"\nSuccessful requests: "
            f"{result['successful_requests']}"
        )

        print(
            f"Failed requests: "
            f"{result['failed_requests']}"
        )

        print(
            f"Success rate: "
            f"{result['success_rate']}%"
        )

        # ----------------------------------------------------
        # LATENCY
        # ----------------------------------------------------

        print(
            f"\nAverage latency: "
            f"{result['average_ms']} ms"
        )

        print(
            f"Median latency: "
            f"{result['median_ms']} ms"
        )

        print(
            f"P95 latency: "
            f"{result['p95_ms']} ms"
        )

        print(
            f"Minimum latency: "
            f"{result['min_ms']} ms"
        )

        print(
            f"Maximum latency: "
            f"{result['max_ms']} ms"
        )

        # ----------------------------------------------------
        # HTTP STATUS CODES
        # ----------------------------------------------------

        print(
            f"\nHTTP status codes: "
            f"{result['status_codes']}"
        )

        # ----------------------------------------------------
        # EXCEPTIONS
        # ----------------------------------------------------

        if result["exceptions"]:

            print(
                "\nExceptions detected:"
            )

            for exception in (
                result["exceptions"]
            ):

                print(
                    f"Request "
                    f"{exception['request_number']}: "
                    f"{exception['exception']}"
                )

        # ----------------------------------------------------
        # SUCCESS RATE CHECK
        # ----------------------------------------------------

        if result[
            "success_rate_pass"
        ]:

            print(
                "\n[PASS] HTTP success rate."
            )

        else:

            print(
                "\n[FAIL] HTTP success rate."
            )

        # ----------------------------------------------------
        # AVERAGE LATENCY CHECK
        # ----------------------------------------------------

        if result[
            "average_latency_pass"
        ]:

            print(
                "[PASS] Average latency."
            )

        else:

            print(
                "[FAIL] Average latency."
            )

        # ----------------------------------------------------
        # P95 LATENCY CHECK
        # ----------------------------------------------------

        if result[
            "p95_latency_pass"
        ]:

            print(
                "[PASS] P95 latency."
            )

        else:

            print(
                "[FAIL] P95 latency."
            )

        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        if result[
            "endpoint_pass"
        ]:

            print(
                "\n[PASS] ENDPOINT PERFORMANCE TEST"
            )

        else:

            print(
                "\n[FAIL] ENDPOINT PERFORMANCE TEST"
            )

    # ========================================================
    # 11. SUMMARY TABLE
    # ========================================================

    print("\n" + "=" * 100)

    print(
        "PERFORMANCE SUMMARY"
    )

    print("=" * 100)

    print(
        f"{'Endpoint':<22}"
        f"{'Avg(ms)':<12}"
        f"{'Median(ms)':<14}"
        f"{'P95(ms)':<12}"
        f"{'Success %':<12}"
        f"{'Result':<12}"
    )

    print("-" * 100)

    for result in results:

        endpoint_name = next(
            name
            for name, path in (
                ENDPOINTS.items()
            )
            if path == result[
                "endpoint"
            ]
        )

        endpoint_status = (
            "PASS"
            if result[
                "endpoint_pass"
            ]
            else "FAIL"
        )

        print(
            f"{endpoint_name:<22}"
            f"{result['average_ms']:<12}"
            f"{result['median_ms']:<14}"
            f"{result['p95_ms']:<12}"
            f"{result['success_rate']:<12}"
            f"{endpoint_status:<12}"
        )

    # ========================================================
    # 12. OVERALL RESULTS
    # ========================================================

    total_requests = sum(
        result["iterations"]
        for result in results
    )

    total_successful = sum(
        result[
            "successful_requests"
        ]
        for result in results
    )

    total_failed = sum(
        result[
            "failed_requests"
        ]
        for result in results
    )

    overall_success_rate = (
        total_successful
        / total_requests
        * 100
    )

    endpoints_passed = sum(
        1
        for result in results
        if result[
            "endpoint_pass"
        ]
    )

    endpoints_failed = (
        len(results)
        - endpoints_passed
    )

    all_endpoints_pass = (
        endpoints_failed == 0
    )

    # --------------------------------------------------------
    # OVERALL DISPLAY
    # --------------------------------------------------------

    print("\n" + "=" * 80)

    print(
        "OVERALL PERFORMANCE"
    )

    print("=" * 80)

    print(
        f"Total measured requests: "
        f"{total_requests}"
    )

    print(
        f"Successful requests: "
        f"{total_successful}"
    )

    print(
        f"Failed requests: "
        f"{total_failed}"
    )

    print(
        f"Overall success rate: "
        f"{overall_success_rate:.2f}%"
    )

    print(
        f"Endpoints benchmarked: "
        f"{len(results)}"
    )

    print(
        f"Endpoints passed: "
        f"{endpoints_passed}"
    )

    print(
        f"Endpoints failed: "
        f"{endpoints_failed}"
    )

    # --------------------------------------------------------
    # PROJECT RESULT
    # --------------------------------------------------------

    if all_endpoints_pass:

        print(
            "\n[SUCCESS] ALL ENDPOINT "
            "PERFORMANCE TESTS PASSED."
        )

    else:

        print(
            "\n[WARNING] SOME ENDPOINT "
            "PERFORMANCE TESTS FAILED."
        )

        print(
            "Review HTTP status codes, "
            "exceptions and latency."
        )

    # --------------------------------------------------------
    # BENCHMARK LIMITATIONS
    # --------------------------------------------------------

    print(
        "\n[INFO] Benchmark uses FastAPI TestClient."
    )

    print(
        "[INFO] This is a local application benchmark."
    )

    print(
        "[INFO] It does not simulate real concurrent users."
    )

    print(
        "[INFO] Rate limiting remains enabled."
    )

    print(
        "[INFO] A dedicated client IP is used."
    )

    # ========================================================
    # 13. COMPLETION
    # ========================================================

    print("\n" + "=" * 80)

    print(
        "MODULE 46 BENCHMARK COMPLETED"
    )

    print("=" * 80)

    return results


# ============================================================
# 14. EXECUTION
# ============================================================

if __name__ == "__main__":

    run_benchmark()