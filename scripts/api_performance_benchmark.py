"""
MODULE 51
API PERFORMANCE BENCHMARK

Measures:
- Average response time
- Median response time
- P95 response time
- Minimum and maximum response time
- Successful request throughput
- HTTP status distribution
- HTTP error count

Uses the production app with rate limiting enabled.
"""

import sys
import time
import statistics
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from src.api.main import app


def benchmark_endpoint(
    client,
    endpoint,
    iterations=12,
    warmup=2,
):
    # Warm-up requests
    for _ in range(warmup):
        client.get(endpoint)

    durations = []
    status_counts = Counter()
    benchmark_start = time.perf_counter()

    for _ in range(iterations):
        request_start = time.perf_counter()

        response = client.get(endpoint)

        request_end = time.perf_counter()

        duration_ms = (
            request_end - request_start
        ) * 1000

        status_counts[response.status_code] += 1

        # Only successful responses count toward latency stats.
        if 200 <= response.status_code < 300:
            durations.append(duration_ms)

    benchmark_end = time.perf_counter()

    total_seconds = (
        benchmark_end - benchmark_start
    )

    errors = sum(
        count
        for status, count in status_counts.items()
        if status >= 400
    )

    sorted_durations = sorted(durations)

    if sorted_durations:
        p95_index = int(
            0.95 * (len(sorted_durations) - 1)
        )

        p95 = sorted_durations[p95_index]

        average = statistics.mean(durations)
        median = statistics.median(durations)
        minimum = min(durations)
        maximum = max(durations)
    else:
        p95 = average = median = minimum = maximum = 0

    successful_throughput = (
        len(durations) / total_seconds
        if total_seconds > 0
        else 0
    )

    return {
        "endpoint": endpoint,
        "iterations": iterations,
        "successful_requests": len(durations),
        "average_ms": average,
        "median_ms": median,
        "p95_ms": p95,
        "min_ms": minimum,
        "max_ms": maximum,
        "throughput_rps": successful_throughput,
        "errors": errors,
        "status_counts": dict(status_counts),
    }


def main():
    client = TestClient(app)

    endpoints = [
        "/",
        "/health",
        "/api/v1/info",
    ]

    iterations = 12
    warmup = 2

    print("\nMODULE 51 API PERFORMANCE BENCHMARK")
    print("=" * 90)
    print(f"Iterations per endpoint: {iterations}")
    print(f"Warm-up requests: {warmup}")
    print(f"Total requests planned: {(iterations + warmup) * len(endpoints)}")
    print("Rate limiting: ENABLED (production application)")
    print("Compression: Current application configuration")
    print("Latency: Successful HTTP 2xx requests only")
    print("=" * 90)

    results = []

    for endpoint in endpoints:
        result = benchmark_endpoint(
            client=client,
            endpoint=endpoint,
            iterations=iterations,
            warmup=warmup,
        )

        results.append(result)

        print(f"\nEndpoint: {result['endpoint']}")
        print(f"Requests measured: {result['iterations']}")
        print(f"Successful requests: {result['successful_requests']}")
        print(f"Average: {result['average_ms']:.3f} ms")
        print(f"Median: {result['median_ms']:.3f} ms")
        print(f"P95: {result['p95_ms']:.3f} ms")
        print(f"Minimum: {result['min_ms']:.3f} ms")
        print(f"Maximum: {result['max_ms']:.3f} ms")
        print(
            f"Successful throughput: "
            f"{result['throughput_rps']:.2f} requests/sec"
        )
        print(f"Errors: {result['errors']}")
        print(f"HTTP status distribution: {result['status_counts']}")
        print("-" * 90)

    print("\nBENCHMARK SUMMARY")
    print("=" * 90)

    for result in results:
        print(
            f"{result['endpoint']:<20}"
            f"Avg={result['average_ms']:>8.3f} ms | "
            f"P95={result['p95_ms']:>8.3f} ms | "
            f"RPS={result['throughput_rps']:>8.2f} | "
            f"Success={result['successful_requests']:>3} | "
            f"Errors={result['errors']}"
        )


if __name__ == "__main__":
    main()
