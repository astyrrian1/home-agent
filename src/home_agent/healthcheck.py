"""Simple HTTP liveness probe for container and Quadlet health checks."""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request


def check_health(url: str, timeout: float = 5.0) -> bool:
    """Return True if the healthz endpoint responds with HTTP 200."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 0)) == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    port = os.environ.get("HOME_AGENT_PORT", "8193").strip() or "8193"
    url = args[0] if args else f"http://127.0.0.1:{port}/healthz"
    return 0 if check_health(url) else 1


if __name__ == "__main__":
    raise SystemExit(main())
