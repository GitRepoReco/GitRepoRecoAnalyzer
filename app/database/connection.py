import psycopg2
import psycopg2.extensions
from pgvector.psycopg2 import register_vector

from config import (
    DB_API_STATEMENT_TIMEOUT_MS,
    DB_LOCK_TIMEOUT_MS,
    DB_STATEMENT_TIMEOUT_MS,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)


def get_connection(purpose: str = "job") -> psycopg2.extensions.connection:
    """Connexion PostgreSQL avec le type pgvector enregistré (vector <-> numpy.ndarray).

    La base est partagée avec le collecteur, l'encodeur et l'API : chaque connexion porte des garde-fous côté serveur
    (statement_timeout, lock_timeout, idle_in_transaction_session_timeout) pour qu'une requête de l'analyseur ne
    puisse jamais bloquer ni retenir les autres services. `purpose="api"` : timeout court (routes HTTP) ;
    `purpose="job"` : timeout long (analyses). Le mot de passe n'est jamais écrit dans les logs.
    """
    statement_ms = DB_API_STATEMENT_TIMEOUT_MS if purpose == "api" else DB_STATEMENT_TIMEOUT_MS
    conn = psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        database=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
        connect_timeout=10,
        application_name=f"gitreporeco-analyzer-{purpose}",
        options=(f"-c statement_timeout={statement_ms} -c lock_timeout={DB_LOCK_TIMEOUT_MS} "
                 f"-c idle_in_transaction_session_timeout={max(statement_ms, 60_000)}"),
    )
    if purpose == "job":          # les routes de l'API ne manipulent pas de vecteurs
        register_vector(conn)
    return conn
