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


# --- PostgreSQL (même base que le collecteur, l'encodeur et l'API) ---
POSTGRES_HOST: str = _str("POSTGRES_HOST", "postgres")
POSTGRES_PORT: int = _int("POSTGRES_PORT", 5432)
POSTGRES_DB: str = _str("POSTGRES_DB", "github_data")
# Aucun défaut sûr pour le compte : il est fourni par le compose (compte de l'analyseur, créé par GitRepoSetup)
POSTGRES_USER: str = _str("POSTGRES_USER", "")
POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "")

# --- Embeddings produits par GitRepoRecoEncoder ---
EMBEDDINGS_TABLE: str = _str("EMBEDDINGS_TABLE", "embedding.repo_embeddings")   # créée par GitRepoSetup
MODEL_NAME: str = _str("MODEL_NAME", "intfloat/multilingual-e5-base")
EMBEDDING_DIM: int = _int("EMBEDDING_DIM", 768)

# --- Fenêtre analysée ("l'actuel") ---
# Ce qui définit l'appartenance à la fenêtre :
#   first_seen : repos dont l'embedding est apparu pour la première fois pendant la fenêtre (défaut). La date est
#                enregistrée par l'analyseur lui-même (table analyzer.seen) : collected_at (réécrit par
#                l'UPSERT du collecteur) et embedded_at (retouché par l'encodeur) ne permettent pas de savoir
#                quand un repo est réellement arrivé, voir le README.
#   created_at : repos créés sur GitHub pendant la fenêtre (cohortes de l'écosystème ; biaisé vers les petits repos)
WINDOW_AXIS: str = _str("WINDOW_AXIS", "first_seen")
WINDOW_DAYS: int = _int("WINDOW_DAYS", 7)
MIN_WINDOW_SIZE: int = _int("MIN_WINDOW_SIZE", 300)
# Taille des échantillons comparés (référence et fenêtre). Les métriques sensibles à la taille
# (MMD, AUC, Fréchet, JS) sont toujours calculées à taille égale, et la calibration aussi.
EVAL_SIZE: int = _int("EVAL_SIZE", 2000)

# --- Baseline (référence figée) ---
REFERENCE_SIZE: int = _int("REFERENCE_SIZE", 20000)          # moitié "fit" + moitié "eval"
MIN_EMBEDDINGS_FOR_BASELINE: int = _int("MIN_EMBEDDINGS_FOR_BASELINE", 5000)
# Création automatique de la première baseline, mais SEULEMENT quand au moins MIN_BASELINE_COVERAGE des repos sont
# encodés : figer un corpus à moitié encodé ferait passer la fin du backfill de l'encodeur pour de la dérive.
AUTO_BASELINE: bool = _bool("AUTO_BASELINE", True)
# Part minimale des repos déjà encodés pour accepter une baseline (évite de figer un corpus à moitié encodé)
MIN_BASELINE_COVERAGE: float = _float("MIN_BASELINE_COVERAGE", 0.95)
N_CLUSTERS: int = _int("N_CLUSTERS", 64)
PCA_COMPONENTS: int = _int("PCA_COMPONENTS", 64)
NOVELTY_PERCENTILE: float = _float("NOVELTY_PERCENTILE", 99.0)
PROBE_COUNT: int = _int("PROBE_COUNT", 50)
PROBE_K: int = _int("PROBE_K", 10)

# --- Calibration et seuils ---
NULL_REPS: int = _int("NULL_REPS", 20)
# Seuils sur la p-value approchée (loi Gamma ajustée sur le null, voir drift/calibration.py)
P_WARN: float = _float("P_WARN", 1e-3)
P_ALERT: float = _float("P_ALERT", 1e-5)
EMERGING_MIN_POINTS: int = _int("EMERGING_MIN_POINTS", 50)
EMERGING_MIN_CLUSTER_SIZE: int = _int("EMERGING_MIN_CLUSTER_SIZE", 15)
COVERAGE_WARN: float = _float("COVERAGE_WARN", 0.98)
COVERAGE_ALERT: float = _float("COVERAGE_ALERT", 0.90)
RECO_OVERLAP_WARN: float = _float("RECO_OVERLAP_WARN", 0.70)
RECO_OVERLAP_ALERT: float = _float("RECO_OVERLAP_ALERT", 0.50)

# --- Visualisation (projection UMAP des embeddings) ---
PROJECTION_DIMS: int = _int("PROJECTION_DIMS", 2)                  # 2 (nuage) ou 3
PROJECTION_NEIGHBORS: int = _int("PROJECTION_NEIGHBORS", 15)      # UMAP : taille du voisinage (plus grand = vue plus globale)
PROJECTION_MIN_DIST: float = _float("PROJECTION_MIN_DIST", 0.1)   # UMAP : 0 = points très serrés, 1 = étalés
PROJECTION_MAX_POINTS: int = _int("PROJECTION_MAX_POINTS", 400_000)   # garde-fou mémoire / durée (échantillon au-delà)
PROJECTION_MIN_POINTS: int = _int("PROJECTION_MIN_POINTS", 200)
PROJECTION_CLUSTERS: int = _int("PROJECTION_CLUSTERS", 0)         # clusters de la carte (noms plus fins que ceux du drift) ; 0 = automatique (~1 pour 700 repos, 12 à 300)
LABEL_README_CHARS: int = _int("LABEL_README_CHARS", 600)         # début du README lu pour nommer les clusters ; 0 = ne pas lire les README
LABEL_SAMPLE: int = _int("LABEL_SAMPLE", 30_000)                  # repos lus une première fois pour choisir le vocabulaire des noms
PROJECTION_KEEP: int = _int("PROJECTION_KEEP", 2)                 # projections conservées en base
PROJECTION_INTERVAL: int = _int("PROJECTION_INTERVAL", 0)         # secondes entre deux projections planifiées ; 0 = manuelles seulement

# --- Exécution ---
ANALYZE_INTERVAL: int = _int("ANALYZE_INTERVAL", 86400)       # secondes entre deux analyses planifiées ; 0 = désactivées
SEEN_SYNC_INTERVAL: int = _int("SEEN_SYNC_INTERVAL", 3600)    # secondes entre deux relevés des nouveaux embeddings
SCHEDULER_ENABLED: bool = _bool("SCHEDULER_ENABLED", True)
# Garde-fous sur la base partagée (millisecondes) : une requête de l'analyseur ne doit jamais bloquer les autres services
DB_STATEMENT_TIMEOUT_MS: int = _int("DB_STATEMENT_TIMEOUT_MS", 900_000)   # analyses (requêtes lourdes)
DB_API_STATEMENT_TIMEOUT_MS: int = _int("DB_API_STATEMENT_TIMEOUT_MS", 15_000)  # routes de l'API
DB_LOCK_TIMEOUT_MS: int = _int("DB_LOCK_TIMEOUT_MS", 5_000)
RANDOM_SEED: int = _int("RANDOM_SEED", 42)
LOG_LEVEL: str = _str("LOG_LEVEL", "INFO").upper()
APP_VERSION: str = _str("APP_VERSION", "dev")

_VALID_AXES = ("first_seen", "created_at")
if WINDOW_AXIS not in _VALID_AXES:
    raise ValueError(
        f"WINDOW_AXIS doit valoir l'une de {_VALID_AXES} (reçu : {WINDOW_AXIS!r}). "
        "collected_at et embedded_at ne sont plus acceptés : ils sont réécrits par le collecteur / l'encodeur."
    )

# Interpolé dans du SQL : on n'accepte que schema.table
if not re.fullmatch(r"[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*", EMBEDDINGS_TABLE):
    raise ValueError(f"EMBEDDINGS_TABLE invalide (attendu schema.table) : {EMBEDDINGS_TABLE!r}")


# --- API et authentification ---
# Secret de signature des jetons (>= 32 caractères) : FACULTATIF. S'il manque, un secret aléatoire est généré au premier
# démarrage et conservé dans analyzer.settings (les jetons survivent aux redémarrages).
AUTH_SECRET: str = os.getenv("AUTH_SECRET", "").strip()
TOKEN_TTL_SECONDS: int = _int("TOKEN_TTL_SECONDS", 12 * 3600)
ALLOW_REGISTRATION: bool = _bool("ALLOW_REGISTRATION", True)
# Lecture (GET /drift/...) ouverte comme les routes /monitoring de l'API principale ; 0 = jeton requis
PROFILE_MAX_REPOS: int = max(1, min(_int("PROFILE_MAX_REPOS", 50), 100))   # repos récupérés par profil GitHub (plafond du schéma : 100)
PUBLIC_READ: bool = _bool("PUBLIC_READ", True)
# Compte administrateur FACULTATIF, créé / resynchronisé au démarrage. S'il n'est pas défini, le PREMIER compte créé via
# /auth/register devient administrateur (seul rôle autorisé à déclencher analyse et baseline) : s'inscrire dès le déploiement.
ADMIN_USERNAME: str = _str("ADMIN_USERNAME", "")
ADMIN_PASSWORD: str = os.getenv("ADMIN_PASSWORD", "")
# Jetons d'inscription (séparés par des virgules). Si au moins un est défini, /auth/register exige un jeton et c'est lui qui fixe
# le rôle : jeton admin => administrateur, jeton viewer => viewer (plusieurs comptes de chaque rôle). La règle « premier compte
# = administrateur » est alors désactivée. Sans aucun jeton défini : comportement historique (aucun jeton demandé).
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
