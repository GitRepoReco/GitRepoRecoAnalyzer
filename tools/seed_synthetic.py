"""Génère un corpus synthétique (schéma github.* + table d'embeddings) pour tester l'analyseur sans données réelles.

Les embeddings sont un mélange de sujets (directions aléatoires) + une composante commune (anisotropie, comme les
vrais modèles e5) + du bruit. Aucun appel réseau, aucun modèle : tout vient de numpy.

  python tools/seed_synthetic.py base   --n 20000                  corpus de référence (collecté il y a 30-120 j)
  python tools/seed_synthetic.py window --n 1500 --scenario none   nouveaux repos collectés cette semaine
      scénarios : none | lowstars | drift | emerging
  python tools/seed_synthetic.py encoder-change --noise 0.15       perturbe tous les vecteurs sans toucher text_hash

Variables : POSTGRES_* (comme l'analyseur ; SEED_POSTGRES_USER/PASSWORD pour un compte administrateur), EMBEDDING_DIM,
EMBEDDINGS_TABLE (embedding.repo_embeddings par défaut, comme GitRepoSetup).
"""
import argparse
import hashlib
import os
import zlib
import sys
from datetime import timedelta

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_values

DIM = int(os.getenv("EMBEDDING_DIM", "768"))
TABLE = os.getenv("EMBEDDINGS_TABLE", "embedding.repo_embeddings")
MODEL = os.getenv("MODEL_NAME", "intfloat/multilingual-e5-base")
N_TOPICS = 40
TOPIC_NAMES = [f"topic{t}" for t in range(N_TOPICS)] + ["quantum-sim"]   # le dernier sert au scénario "emerging"
LANGS = ["Python", "JavaScript", "TypeScript", "Go", "Rust", "Java", "C++", "C#", "Ruby", "PHP", "Shell", "Kotlin"]


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def world(seed: int, dim: int):
    r = np.random.default_rng(seed)
    return {
        "common": unit(r.normal(size=dim)),
        "topics": unit(r.normal(size=(N_TOPICS + 1, dim))),
        "popular": unit(r.normal(size=dim)),
        "topic_lang": r.integers(0, len(LANGS), size=N_TOPICS + 1),
    }


def connect():
    """Compte ADMIN de la base de test (SEED_POSTGRES_USER/PASSWORD si définis : l'analyseur, lui, utilise un compte
    limité POSTGRES_USER, comme gitReader en production)."""
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"), port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "github_data"),
        user=os.getenv("SEED_POSTGRES_USER") or os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("SEED_POSTGRES_PASSWORD") or os.getenv("POSTGRES_PASSWORD", "postgres"),
    )
    return conn


def create_tables(conn) -> None:
    schema, table = TABLE.split(".")
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute("CREATE SCHEMA IF NOT EXISTS github")
        cur.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS github.repositories (
                id VARCHAR(100) PRIMARY KEY, name VARCHAR(255) NOT NULL, full_name VARCHAR(255) UNIQUE NOT NULL,
                description TEXT, stars INTEGER NOT NULL DEFAULT 0, language VARCHAR(100), topics TEXT[],
                created_at TIMESTAMP, updated_at TIMESTAMP, collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS github.readmes (
                id BIGSERIAL PRIMARY KEY, repository_id VARCHAR(100) NOT NULL REFERENCES github.repositories(id),
                commit_sha VARCHAR(100) NOT NULL, content TEXT, collected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (repository_id, commit_sha))""")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                repository_id VARCHAR(100) PRIMARY KEY REFERENCES github.repositories(id) ON DELETE CASCADE,
                embedding vector({DIM}) NOT NULL, text_hash CHAR(64) NOT NULL,
                model_name VARCHAR(100) NOT NULL DEFAULT '{MODEL}', embedded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    conn.commit()


def generate(conn, n: int, prefix: str, kind: str, scenario: str, seed: int, draw: int = 0) -> None:
    w = world(seed, DIM)
    r = np.random.default_rng(seed + zlib.crc32(prefix.encode()) % 10_000 + 1 + 100_003 * draw)   # reproductible
    with conn.cursor() as cur:
        cur.execute("SELECT localtimestamp")   # comme CURRENT_TIMESTAMP du collecteur : heure du serveur, sans fuseau
        now = cur.fetchone()[0]
    is_window = kind == "window"

    weights = np.ones(N_TOPICS)
    if scenario == "drift":
        weights[:8] = 4.0                                # certains sujets doublent ou quadruplent
    weights = weights / weights.sum()
    topic = r.choice(N_TOPICS, size=n, p=weights)
    n_emerging = int(0.12 * n) if (is_window and scenario == "emerging") else 0
    if n_emerging:
        topic[:n_emerging] = N_TOPICS                    # sujet jamais vu dans la référence

    if is_window and scenario == "lowstars":
        stars = 100 + np.exp(r.normal(4.6, 0.8, n))
    else:
        stars = 100 + np.exp(r.normal(5.6, 1.4, n))
    stars = stars.astype(int)
    pop = np.clip((np.log10(stars) - 2.0) / 2.5, 0, 1)   # la popularité influence légèrement le contenu

    noise = r.normal(size=(n, DIM)) / np.sqrt(DIM) * 0.7
    vec = 0.6 * w["common"] + w["topics"][topic] + 0.35 * pop[:, None] * w["popular"] + noise
    if is_window and scenario == "drift":
        vec = vec + 0.25 * w["topics"][r.integers(0, N_TOPICS, size=n)]   # glissement général de contenu
    vec = unit(vec).astype(np.float32)

    ids = [f"R_{prefix}{i}" for i in range(n)]
    langs = np.where(r.random(n) < 0.8, w["topic_lang"][topic], r.integers(0, len(LANGS), size=n))
    if is_window and scenario == "drift":
        langs = np.where(r.random(n) < 0.3, LANGS.index("Rust"), langs)
    days_ago = r.uniform(0, 6, n) if is_window else r.uniform(30, 120, n)
    created_year = r.integers(2012, 2026, size=n)
    readme_len = np.exp(r.normal(6.8, 0.9, n)).astype(int) + 50

    repo_rows, readme_rows, emb_rows = [], [], []
    for i in range(n):
        collected = now - timedelta(seconds=float(days_ago[i]) * 86400)
        created = collected.replace(year=int(created_year[i]), month=1, day=1)
        tname = TOPIC_NAMES[topic[i]]
        text = f"{ids[i]}|{tname}|{stars[i]}|{readme_len[i]}"
        repo_rows.append((ids[i], f"repo{i}", f"{prefix}/repo{i}", "d" * int(r.integers(10, 160)), int(stars[i]),
                          LANGS[langs[i]], [tname, f"t{(topic[i] * 7) % 13}"][: int(r.integers(1, 3))],
                          created, collected, collected))
        readme_rows.append((ids[i], "sha" + ids[i], "w " * (readme_len[i] // 2), collected))
        emb_rows.append((ids[i], vec[i], hashlib.sha256(text.encode()).hexdigest(), MODEL, collected))
    with conn.cursor() as cur:
        execute_values(cur, "INSERT INTO github.repositories (id,name,full_name,description,stars,language,topics,"
                            "created_at,updated_at,collected_at) VALUES %s ON CONFLICT DO NOTHING", repo_rows, page_size=1000)
        execute_values(cur, "INSERT INTO github.readmes (repository_id,commit_sha,content,collected_at) VALUES %s "
                            "ON CONFLICT DO NOTHING", readme_rows, page_size=500)
        execute_values(cur, f"INSERT INTO {TABLE} (repository_id,embedding,text_hash,model_name,embedded_at) VALUES %s "
                            "ON CONFLICT DO NOTHING", emb_rows, page_size=500)
    conn.commit()
    print(f"{n} repos insérés ({kind}, scénario={scenario}, préfixe={prefix}).")


def encoder_change(conn, noise: float, seed: int) -> None:
    """Simule un changement de modèle/prétraitement : mêmes textes (text_hash inchangés), vecteurs différents."""
    r = np.random.default_rng(seed + 99)
    with conn.cursor() as cur:
        cur.execute(f"SELECT repository_id, embedding FROM {TABLE}")
        rows = cur.fetchall()
        out = []
        for rid, v in rows:
            v = np.asarray(v.to_numpy() if hasattr(v, 'to_numpy') else v, dtype=np.float32) + r.normal(size=DIM).astype(np.float32) / np.sqrt(DIM) * noise
            out.append((rid, unit(v)))
        execute_values(cur, f"UPDATE {TABLE} AS t SET embedding = d.e::vector FROM (VALUES %s) AS d(id, e) "
                            "WHERE t.repository_id = d.id", [(i, v.tolist()) for i, v in out], page_size=500)
    conn.commit()
    print(f"{len(rows)} vecteurs perturbés (bruit={noise}).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["base", "window", "encoder-change"])
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--scenario", default="none", choices=["none", "lowstars", "drift", "emerging"])
    p.add_argument("--prefix", default=None)
    p.add_argument("--noise", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--draw", type=int, default=0, help="numéro de tirage (même monde, autres repos)")
    a = p.parse_args()
    conn = connect()
    register_vector(conn) if a.mode != "base" else None
    create_tables(conn)
    register_vector(conn)
    if a.mode == "encoder-change":
        encoder_change(conn, a.noise, a.seed)
    else:
        generate(conn, a.n, a.prefix or ("b" if a.mode == "base" else f"w{a.scenario}"), a.mode, a.scenario, a.seed, a.draw)
    conn.close()


if __name__ == "__main__":
    sys.exit(main())
