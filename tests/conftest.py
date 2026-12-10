import os
import sys

# Reduced dimension for the tests (the code is generic); must be set before any config import
os.environ.setdefault("EMBEDDING_DIM", "64")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("SCHEDULER_ENABLED", "0")                 # the tests trigger the processing themselves
os.environ.setdefault("ADMIN_USERNAME", "admin_test")
os.environ.setdefault("ADMIN_PASSWORD", "correct-horse-battery-staple")
os.environ.setdefault("LOGIN_MAX_FAILURES", "3")
# Reduced settings for the integration tests (corpus of a few thousand repos); set here because config is
# read only once, at first import, sometimes before the integration test module is loaded.
for _k, _v in {"MIN_EMBEDDINGS_FOR_BASELINE": "1000", "REFERENCE_SIZE": "2000", "N_CLUSTERS": "16",
               "MIN_WINDOW_SIZE": "200", "EVAL_SIZE": "500", "PROBE_COUNT": "10", "NULL_REPS": "10"}.items():
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
