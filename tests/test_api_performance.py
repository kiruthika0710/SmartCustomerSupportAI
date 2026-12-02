"""
MODULE 51
API PERFORMANCE & RESPONSE OPTIMIZATION

Tests:
- GZip response compression
- Compression threshold
- Client compression negotiation
- Response body integrity
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.gzip import GZipMiddleware


def create_compression_test_app(
    minimum_size: int = 500,
) -> FastAPI:
    """Create a small test app with GZip compression enabled."""

    app = FastAPI()

    app.add_middleware(
        GZipMiddleware,
        minimum_size=minimum_size,
    )

    @app.get("/large")
    def large_response():
        return {
            "message": "performance test payload " * 50,
        }

    @app.get("/small")
    def small_response():
        return {
            "message": "small response",
        }

    return app


def test_gzip_compresses_large_response():
    """Large response should be compressed when client supports GZip."""

    app = create_compression_test_app()
    client = TestClient(app)

    response = client.get(
        "/large",
        headers={"Accept-Encoding": "gzip"},
    )

    assert response.status_code == 200
    assert response.headers.get("content-encoding") == "gzip"
    assert "message" in response.json()


def test_gzip_skips_small_response():
    """Small response should not be compressed below threshold."""

    app = create_compression_test_app(
        minimum_size=500,
    )

    client = TestClient(app)

    response = client.get(
        "/small",
        headers={"Accept-Encoding": "gzip"},
    )

    assert response.status_code == 200
    assert response.headers.get("content-encoding") != "gzip"
    assert "message" in response.json()


def test_gzip_not_used_without_client_support():
    """Compression should not be used when client doesn't request it."""

    app = create_compression_test_app()
    client = TestClient(app)

    response = client.get(
        "/large",
        headers={"Accept-Encoding": "identity"},
    )

    assert response.status_code == 200
    assert response.headers.get("content-encoding") != "gzip"
    assert "message" in response.json()


def test_gzip_response_body_integrity():
    """Compressed response should preserve the original JSON data."""

    app = create_compression_test_app()
    client = TestClient(app)

    response = client.get(
        "/large",
        headers={"Accept-Encoding": "gzip"},
    )

    data = response.json()

    assert response.status_code == 200
    assert data["message"] == "performance test payload " * 50