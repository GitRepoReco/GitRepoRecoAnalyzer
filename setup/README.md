# À ajouter à GitRepoSetup

> Mise à jour (profils GitHub) : `init-scripts/05_schema_profiles.sql` (nom utilisé en production) et `init-users/40_analyzer_user.py`
> sont à jour ici ; les droits sur `profiles` sont aussi ajoutés dans `10_collector_user.py` (DML) et `20_reader_user.py` (lecture).

Deux fichiers, à copier tels quels :

| Fichier | Destination dans GitRepoSetup |
|---|---|
| `init-scripts/04_schema_analyzer.sql` | `app/init-scripts/04_schema_analyzer.sql` |
| `init-users/40_analyzer_user.py` | `app/init-users/40_analyzer_user.py` |

Aucune autre modification de code : `init_db.py` les exécute dans l'ordre alphanumérique (le SQL après `03_schema_embeding.sql`,
le rôle après `30_embeder_user.py`), comme les autres. Les deux sont idempotents (Setup est rejoué à chaque `up`).

## `docker-compose.yml` de GitRepoSetup

**1. Donner les identifiants au conteneur d'initialisation** (`gitreporeco-setup`, section `environment`) :

```yaml
      ANALYZER_DB_USER: ${ANALYZER_DB_USER:-github_analyzer}
      ANALYZER_DB_PASSWORD: ${ANALYZER_DB_PASSWORD:-analyzer_password_change_me}
```

**2. Ajouter le service de l'analyseur** (même style que `gitreporeco-api`). Seuls l'utilisateur et le mot de passe sont
requis ; la table d'embeddings (`embedding.repo_embeddings`), la base et l'hôte ont les bons défauts :

```yaml
  gitreporeco-analyzer:
    image: ghcr.io/gitreporeco/gitrepoanalyzer:v1.0.0      # nom = dépôt GitHub en minuscules ; l'image est publiée sur tag vX.Y.Z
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
      - "${ANALYZER_PORT:-8001}:8000"          # 8000 est déjà pris par gitreporeco-api

    mem_limit: 2g
    cpus: 2

    networks:
      - gitreporeco-net
```

(Le `HEALTHCHECK` est dans l'image ; `gitreporeco-web` peut dépendre de `gitreporeco-analyzer` avec
`condition: service_healthy` si besoin.)

## `.env` de GitRepoSetup

```env
# Utilisateur dédié GitRepoAnalyzer (lecture seule sur 3 tables + DML sur son schéma `analyzer`)
ANALYZER_DB_USER=github_analyzer
ANALYZER_DB_PASSWORD=analyzer_password_change_me
```

## Droits donnés au rôle (`40_analyzer_user.py`)

Le script n'utilise que les fonctions existantes de `_role_utils.py` (même forme que `30_embeder_user.py`) :

* `CONNECT` sur la base, puis `revoke_all_schemas` ;
* `grant_schema_read_only` sur `github` et `embedding` (lecture seule) ;
* `grant_schema_dml` sur `analyzer` (`SELECT/INSERT/UPDATE/DELETE` + séquences, y compris les futures tables) ;
* aucun droit de création, aucun accès à `monitoring` ni à `public`.

Compromis assumé : la lecture porte sur tout le schéma `github` (donc aussi `repository_snapshots` et `collection_progress`,
dont l'analyseur n'a pas besoin) et sur les futures tables de ces schémas, comme pour `embeder` et `reader`. Si l'on veut
la lecture limitée aux 3 tables utilisées (`github.repositories`, `github.readmes`, `embedding.repo_embeddings`), il suffit
d'ajouter à `_role_utils.py` une fonction `grant_table_read_only(cur, schema_name, table_name, username)` (USAGE sur le
schéma + `GRANT SELECT ON TABLE`) et de l'appeler trois fois à la place des deux `grant_schema_read_only`.

L'index HNSW de `embedding.repo_embeddings` (commenté dans `03_schema_embeding.sql`) accélère les requêtes de voisins
de l'analyseur : à créer une fois les vecteurs chargés, comme prévu.
