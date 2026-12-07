import os
import sys

# Dimension réduite pour les tests (le code est générique) ; doit être posée avant tout import de config
os.environ.setdefault("EMBEDDING_DIM", "64")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("SCHEDULER_ENABLED", "0")                 # les tests déclenchent eux-mêmes les traitements
os.environ.setdefault("ADMIN_USERNAME", "admin_test")
os.environ.setdefault("ADMIN_PASSWORD", "correct-horse-battery-staple")
os.environ.setdefault("LOGIN_MAX_FAILURES", "3")
# Réglages réduits pour les tests d'intégration (corpus de quelques milliers de repos) ; posés ici car config est
# lu une seule fois, à la première importation, parfois avant le chargement du module de test d'intégration.
for _k, _v in {"MIN_EMBEDDINGS_FOR_BASELINE": "1000", "REFERENCE_SIZE": "2000", "N_CLUSTERS": "16",
               "MIN_WINDOW_SIZE": "200", "EVAL_SIZE": "500", "PROBE_COUNT": "10", "NULL_REPS": "10"}.items():
    os.environ.setdefault(_k, _v)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
