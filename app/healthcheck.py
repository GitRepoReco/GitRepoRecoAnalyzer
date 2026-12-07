#!/usr/bin/env python3
"""Healthcheck Docker : GET /health doit répondre 200 (service vivant ET base joignable).

Une base pas encore prête pour l'analyse (table d'embeddings absente...) n'est pas une panne : /health répond 200 et
l'état détaillé est dans /status. Le conteneur n'est donc pas redémarré pour ça."""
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
