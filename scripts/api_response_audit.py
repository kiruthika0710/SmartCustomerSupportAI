"""
MODULE 51
API RESPONSE SIZE & COMPRESSION AUDIT
"""

import sys
import gzip
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from src.api.main import app


def main():
    client = TestClient(app)

    paths = [
        "/",
        "/health",
        "/api/v1/info",
    ]

    print("\nAPI COMPRESSION AUDIT")
    print("=" * 85)

    for path in paths:
        response = client.get(
            path,
            headers={"Accept-Encoding": "gzip"},
        )

        original_bytes = len(response.content)

        estimated_gzip = gzip.compress(
            response.content,
            compresslevel=6,
        )

        compressed_bytes = len(estimated_gzip)

        if original_bytes > 0:
            savings_percent = (
                (original_bytes - compressed_bytes)
                / original_bytes
            ) * 100
        else:
            savings_percent = 0

        print(f"\nEndpoint: {path}")
        print(f"Status: {response.status_code}")
        print(f"Original size: {original_bytes} bytes")
        print(f"Estimated GZip size: {compressed_bytes} bytes")
        print(f"Estimated savings: {savings_percent:.2f}%")
        print(
            "Actual Content-Encoding:",
            response.headers.get("content-encoding", "none"),
        )
        print("-" * 85)


if __name__ == "__main__":
    main()