# To add to GitRepoSetup

> Update (GitHub profiles): `init-scripts/05_schema_profiles.sql` (name used in production) and `init-users/40_analyzer_user.py`
> are up to date here; the privileges on `profiles` are also added in `10_collector_user.py` (DML) and `20_reader_user.py` (read).

Two files, to be copied as is:

| File | Destination in GitRepoSetup |
|---|---|
| `init-scripts/04_schema_analyzer.sql` | `app/init-scripts/04_schema_analyzer.sql` |
| `init-users/40_analyzer_user.py` | `app/init-users/40_analyzer_user.py` |

No other code change: `init_db.py` runs them in alphanumeric order (the SQL after `03_schema_embeding.sql`,
the role after `30_embeder_user.py`), like the others. Both are idempotent (Setup is replayed on every `up`).

## GitRepoSetup's `docker-compose.yml`

**1. Give the credentials to the initialization container** (`gitreporeco-setup`, `environment` section):

```yaml
      ANALYZER_DB_USER: ${ANALYZER_DB_USER:-github_analyzer}
      ANALYZER_DB_PASSWORD: ${ANALYZER_DB_PASSWORD:-analyzer_password_change_me}
```

**2. Add the analyzer service** (same style as `gitreporeco-api`). Only the user and the password are
required; the embeddings table (`embedding.repo_embeddings`), the database and the host have the right defaults:

```yaml
  gitreporeco-analyzer:
    image: ghcr.io/gitreporeco/gitrepoanalyzer:v1.0.0      # name = lowercase GitHub repository; the image is published on tag vX.Y.Z
    container_name: gitreporeco_analyzer
    restart: unless-stopped

    depends_on:
      postgres:
        condition: service_healthy
      gitreporeco-setup:
        condition: service_completed_successfully

    environment:
      POSTGRES_HOST: postgres
      POSTGRES_PORT: ${POSTGRES_PORT:-5432}
      POSTGRES_DB: ${POSTGRES_DB:-github_data}
      POSTGRES_USER: ${ANALYZER_DB_USER:-github_analyzer}
      POSTGRES_PASSWORD: ${ANALYZER_DB_PASSWORD:-analyzer_password_change_me}
      LOG_LEVEL: ${LOG_LEVEL:-INFO}

    ports:
      - "${ANALYZER_PORT:-8001}:8000"          # 8000 is already taken by gitreporeco-api

    mem_limit: 2g
    cpus: 2

    networks:
      - gitreporeco-net
```

(The `HEALTHCHECK` is in the image; `gitreporeco-web` can depend on `gitreporeco-analyzer` with
`condition: service_healthy` if needed.)

## GitRepoSetup's `.env`

```env
# Dedicated GitRepoAnalyzer user (read-only on 3 tables + DML on its `analyzer` schema)
ANALYZER_DB_USER=github_analyzer
ANALYZER_DB_PASSWORD=analyzer_password_change_me
```

## Privileges given to the role (`40_analyzer_user.py`)

The script only uses the existing functions of `_role_utils.py` (same shape as `30_embeder_user.py`):

* `CONNECT` on the database, then `revoke_all_schemas`;
* `grant_schema_read_only` on `github` and `embedding` (read-only);
* `grant_schema_dml` on `analyzer` (`SELECT/INSERT/UPDATE/DELETE` + sequences, including future tables);
* no creation privilege, no access to `monitoring` or `public`.

Accepted trade-off: reading covers the whole `github` schema (hence also `repository_snapshots` and `collection_progress`,
which the analyzer does not need) and the future tables of these schemas, as for `embeder` and `reader`. If you want
reading limited to the 3 tables used (`github.repositories`, `github.readmes`, `embedding.repo_embeddings`), simply
add to `_role_utils.py` a function `grant_table_read_only(cur, schema_name, table_name, username)` (USAGE on the
schema + `GRANT SELECT ON TABLE`) and call it three times in place of the two `grant_schema_read_only`.

The HNSW index of `embedding.repo_embeddings` (commented out in `03_schema_embeding.sql`) speeds up the analyzer's neighbor
queries: to be created once the vectors are loaded, as planned.
