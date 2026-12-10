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
    """PostgreSQL connection with the pgvector type registered (vector <-> numpy.ndarray).

    The database is shared with the collector, the encoder and the API: each connection carries server-side safeguards
    (statement_timeout, lock_timeout, idle_in_transaction_session_timeout) so that an analyzer query can
    never block or hold up the other services. `purpose="api"`: short timeout (HTTP routes);
    `purpose="job"`: long timeout (analyses). The password is never written to the logs.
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
    if purpose == "job":          # the API routes do not handle vectors
        register_vector(conn)
    return conn
