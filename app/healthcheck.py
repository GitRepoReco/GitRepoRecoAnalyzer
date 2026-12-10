#!/usr/bin/env python3
"""Docker healthcheck: GET /health must answer 200 (service alive AND database reachable).

A database not yet ready for analysis (embeddings table missing...) is not an outage: /health answers 200 and
the detailed state is in /status. The container is therefore not restarted for that."""
import sys
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8000/health"


def main() -> int:
    try:
        with urllib.request.urlopen(URL, timeout=5) as response:
            if response.getcode() == 200:
                print(f"OK {URL}")
                return 0
            print(f"KO {URL} code={response.getcode()}")
    except (urllib.error.URLError, OSError) as exc:
        print(f"KO {URL} : {exc}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
