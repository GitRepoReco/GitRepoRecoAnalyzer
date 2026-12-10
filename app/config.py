import os
import re

from dotenv import load_dotenv

load_dotenv()


def _str(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


# --- PostgreSQL (same database as the collector, the encoder and the API) ---
POSTGRES_HOST: str = _str("POSTGRES_HOST", "postgres")
POSTGRES_PORT: int = _int("POSTGRES_PORT", 5432)
POSTGRES_DB: str = _str("POSTGRES_DB", "github_data")
# No safe default for the account: it is provided by the compose file (analyzer account, created by GitRepoSetup)
POSTGRES_USER: str = _str("POSTGRES_USER", "")
POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "")

# --- Embeddings produced by GitRepoRecoEncoder ---
EMBEDDINGS_TABLE: str = _str("EMBEDDINGS_TABLE", "embedding.repo_embeddings")   # created by GitRepoSetup
MODEL_NAME: str = _str("MODEL_NAME", "intfloat/multilingual-e5-base")
EMBEDDING_DIM: int = _int("EMBEDDING_DIM", 768)

# --- Analyzed window ("the current data") ---
# What defines membership in the window:
#   first_seen : repos whose embedding first appeared during the window (default). The date is
#                recorded by the analyzer itself (table analyzer.seen): collected_at (rewritten by
#                the collector's UPSERT) and embedded_at (touched up by the encoder) do not tell
#                when a repo really arrived, see the README.
#   created_at : repos created on GitHub during the window (ecosystem cohorts; biased toward small repos)
WINDOW_AXIS: str = _str("WINDOW_AXIS", "first_seen")
WINDOW_DAYS: int = _int("WINDOW_DAYS", 7)
MIN_WINDOW_SIZE: int = _int("MIN_WINDOW_SIZE", 300)
# Size of the compared samples (reference and window). Size-sensitive metrics
# (MMD, AUC, Fréchet, JS) are always computed at equal size, and so is the calibration.
EVAL_SIZE: int = _int("EVAL_SIZE", 2000)

# --- Baseline (frozen reference) ---
REFERENCE_SIZE: int = _int("REFERENCE_SIZE", 20000)          # half "fit" + half "eval"
MIN_EMBEDDINGS_FOR_BASELINE: int = _int("MIN_EMBEDDINGS_FOR_BASELINE", 5000)
# Automatic creation of the first baseline, but ONLY when at least MIN_BASELINE_COVERAGE of the repos are
# encoded: freezing a half-encoded corpus would make the end of the encoder's backfill look like drift.
AUTO_BASELINE: bool = _bool("AUTO_BASELINE", True)
# Minimum share of already-encoded repos to accept a baseline (avoids freezing a half-encoded corpus)
MIN_BASELINE_COVERAGE: float = _float("MIN_BASELINE_COVERAGE", 0.95)
N_CLUSTERS: int = _int("N_CLUSTERS", 64)
PCA_COMPONENTS: int = _int("PCA_COMPONENTS", 64)
NOVELTY_PERCENTILE: float = _float("NOVELTY_PERCENTILE", 99.0)
PROBE_COUNT: int = _int("PROBE_COUNT", 50)
PROBE_K: int = _int("PROBE_K", 10)

# --- Calibration and thresholds ---
NULL_REPS: int = _int("NULL_REPS", 20)
# Thresholds on the approximate p-value (Gamma distribution fitted on the null, see drift/calibration.py)
P_WARN: float = _float("P_WARN", 1e-3)
P_ALERT: float = _float("P_ALERT", 1e-5)
EMERGING_MIN_POINTS: int = _int("EMERGING_MIN_POINTS", 50)
EMERGING_MIN_CLUSTER_SIZE: int = _int("EMERGING_MIN_CLUSTER_SIZE", 15)
COVERAGE_WARN: float = _float("COVERAGE_WARN", 0.98)
COVERAGE_ALERT: float = _float("COVERAGE_ALERT", 0.90)
RECO_OVERLAP_WARN: float = _float("RECO_OVERLAP_WARN", 0.70)
RECO_OVERLAP_ALERT: float = _float("RECO_OVERLAP_ALERT", 0.50)

# --- Visualization (UMAP projection of the embeddings) ---
def _dims(value: str) -> tuple[int, ...]:
    """"2,3" -> (2, 3). Anything but 2 and 3 is ignored; empty/invalid -> both."""
    out = tuple(sorted({int(x) for x in value.replace(";", ",").split(",") if x.strip() in ("2", "3")}))
    return out or (2, 3)


PROJECTION_DIMS: tuple[int, ...] = _dims(os.getenv("PROJECTION_DIMS", "2,3"))   # projections computed by each job: 2 (scatter), 3, or both
PROJECTION_NEIGHBORS: int = _int("PROJECTION_NEIGHBORS", 15)      # UMAP: neighborhood size (larger = more global view)
PROJECTION_MIN_DIST: float = _float("PROJECTION_MIN_DIST", 0.1)   # UMAP: 0 = tightly packed points, 1 = spread out
PROJECTION_MAX_POINTS: int = _int("PROJECTION_MAX_POINTS", 400_000)   # memory / duration safeguard (sampled beyond this)
PROJECTION_MIN_POINTS: int = _int("PROJECTION_MIN_POINTS", 200)
PROJECTION_CLUSTERS: int = _int("PROJECTION_CLUSTERS", 0)         # clusters of the map (finer names than the drift ones); 0 = automatic (~1 per 700 repos, 12 to 300)
LABEL_README_CHARS: int = _int("LABEL_README_CHARS", 600)         # beginning of the README read to name the clusters; 0 = do not read READMEs
LABEL_SAMPLE: int = _int("LABEL_SAMPLE", 30_000)                  # repos read a first time to choose the vocabulary of the names
PROJECTION_KEEP: int = _int("PROJECTION_KEEP", 2)                 # projections kept in the database
PROJECTION_INTERVAL: int = _int("PROJECTION_INTERVAL", 0)         # seconds between two scheduled projections; 0 = manual only

# --- Execution ---
ANALYZE_INTERVAL: int = _int("ANALYZE_INTERVAL", 86400)       # seconds between two scheduled analyses; 0 = disabled
SEEN_SYNC_INTERVAL: int = _int("SEEN_SYNC_INTERVAL", 3600)    # seconds between two scans for new embeddings
SCHEDULER_ENABLED: bool = _bool("SCHEDULER_ENABLED", True)
# Safeguards on the shared database (milliseconds): an analyzer query must never block the other services
DB_STATEMENT_TIMEOUT_MS: int = _int("DB_STATEMENT_TIMEOUT_MS", 900_000)   # analyses (heavy queries)
DB_API_STATEMENT_TIMEOUT_MS: int = _int("DB_API_STATEMENT_TIMEOUT_MS", 15_000)  # API routes
DB_LOCK_TIMEOUT_MS: int = _int("DB_LOCK_TIMEOUT_MS", 5_000)
RANDOM_SEED: int = _int("RANDOM_SEED", 42)
LOG_LEVEL: str = _str("LOG_LEVEL", "INFO").upper()
APP_VERSION: str = _str("APP_VERSION", "dev")

_VALID_AXES = ("first_seen", "created_at")
if WINDOW_AXIS not in _VALID_AXES:
    raise ValueError(
        f"WINDOW_AXIS must be one of {_VALID_AXES} (received: {WINDOW_AXIS!r}). "
        "collected_at and embedded_at are no longer accepted: they are rewritten by the collector / the encoder."
    )

# Interpolated into SQL: only schema.table is accepted
if not re.fullmatch(r"[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*", EMBEDDINGS_TABLE):
    raise ValueError(f"EMBEDDINGS_TABLE invalid (expected schema.table): {EMBEDDINGS_TABLE!r}")


# --- API and authentication ---
# Token signing secret (>= 32 characters): OPTIONAL. If missing, a random secret is generated on first
# startup and kept in analyzer.settings (tokens survive restarts).
AUTH_SECRET: str = os.getenv("AUTH_SECRET", "").strip()
TOKEN_TTL_SECONDS: int = _int("TOKEN_TTL_SECONDS", 12 * 3600)
ALLOW_REGISTRATION: bool = _bool("ALLOW_REGISTRATION", True)
# Reads (GET /drift/...) are open like the /monitoring routes of the main API; 0 = token required
PROFILE_MAX_REPOS: int = max(1, min(_int("PROFILE_MAX_REPOS", 50), 100))   # repos fetched per GitHub profile (schema ceiling: 100)
PUBLIC_READ: bool = _bool("PUBLIC_READ", True)
# OPTIONAL administrator account, created / resynchronized at startup. If not defined, the FIRST account created via
# /auth/register becomes administrator (the only role allowed to trigger analysis and baseline): register right after deployment.
ADMIN_USERNAME: str = _str("ADMIN_USERNAME", "")
ADMIN_PASSWORD: str = os.getenv("ADMIN_PASSWORD", "")
# Registration tokens (comma-separated). If at least one is defined, /auth/register requires a token and it is the token that sets
# the role: admin token => administrator, viewer token => viewer (several accounts of each role). The "first account
# = administrator" rule is then disabled. With no token defined: historical behavior (no token required).
def _tokens(name: str) -> list[str]:
    return [t.strip() for t in os.getenv(name, "").split(",") if t.strip()]


REGISTRATION_TOKENS_ADMIN: list[str] = _tokens("REGISTRATION_TOKEN_ADMIN")
REGISTRATION_TOKENS_VIEWER: list[str] = _tokens("REGISTRATION_TOKEN_VIEWER")
LOGIN_MAX_FAILURES: int = _int("LOGIN_MAX_FAILURES", 5)
LOGIN_LOCK_SECONDS: int = _int("LOGIN_LOCK_SECONDS", 300)
CORS_ORIGINS: list[str] = [o.strip().rstrip("/") for o in os.getenv(
    "CORS_ORIGINS",
    "http://localhost:4200,https://reporeco.duckdns.org,http://reporeco.duckdns.org,"
    "https://gitreporeco.duckdns.org,http://gitreporeco.duckdns.org",
).split(",") if o.strip()]
