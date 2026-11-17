"""Run a lightweight smoke test against the containerized API."""

import argparse
import json
import time
from collections.abc import Callable
from typing import Any

import httpx


def poll(
    check: Callable[[], httpx.Response],
    *,
    timeout_seconds: float,
    interval_seconds: float,
) -> httpx.Response:
    """Poll an endpoint while the API loads its embedding model."""
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = check()
            if response.status_code < 500:
                return response
        except httpx.HTTPError as error:
            last_error = error
        time.sleep(interval_seconds)
    if last_error is not None:
        raise RuntimeError(f"API did not become reachable: {last_error}") from last_error
    raise RuntimeError(f"API did not become ready within {timeout_seconds:.0f}s")


def assert_json_response(response: httpx.Response, *, expected_status: int) -> Any:
    if response.status_code != expected_status:
        raise RuntimeError(
            f"Unexpected HTTP {response.status_code}; expected {expected_status}: "
            f"{response.text[:300]}"
        )
    try:
        return response.json()
    except json.JSONDecodeError as error:
        raise RuntimeError("API returned a non-JSON response") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the Docker Compose API service.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--interval", type=float, default=3)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    with httpx.Client(timeout=10) as client:
        health = poll(
            lambda: client.get(f"{base_url}/health"),
            timeout_seconds=args.timeout,
            interval_seconds=args.interval,
        )
        health_body = assert_json_response(health, expected_status=200)
        request_id = health.headers.get("x-request-id")
        if health_body.get("status") != "ok" or not request_id:
            raise RuntimeError("Health response is missing status=ok or X-Request-ID")
        print(f"[PASS] /health status=ok request_id={request_id}")

        ready = client.get(f"{base_url}/ready")
        ready_body = assert_json_response(ready, expected_status=200)
        dependencies = ready_body.get("dependencies", {})
        if ready_body.get("status") != "ready" or set(dependencies.values()) != {"ok"}:
            raise RuntimeError(f"Readiness check failed: {ready_body}")
        print(f"[PASS] /ready dependencies={dependencies}")

        documents = client.get(f"{base_url}/documents")
        document_body = assert_json_response(documents, expected_status=200)
        if not isinstance(document_body, list):
            raise TypeError("/documents response is not a JSON list")
        print(f"[PASS] /documents indexed_documents={len(document_body)}")

    print("Docker smoke test passed")


if __name__ == "__main__":
    main()
