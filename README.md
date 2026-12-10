# GitRepoReco Analyzer

Data analyzer of **RepoReco** (GitHub repo recommendation, M2 AI — Université du Mans). It monitors the
embeddings table produced by [GitRepoRecoEncoder](https://github.com/GitRepoReco/GitRepoRecoEncoder) and detects
**data drift**: do the repos arriving today resemble those the system was built on?

It is a **second API** of the project (FastAPI, port 8000 in the container, like [GitRepoAPI](https://github.com/GitRepoReco/GitRepoAPI)):
healthcheck, reading of the results, remote triggering of an analysis, user accounts. An internal scheduler
launches the analysis every day. Same PostgreSQL database as the other services, **existing accounts** (no role created),
results written to a dedicated `analyzer` schema, created by **GitRepoSetup**.

---

## Principle

1. **Baseline**: a frozen snapshot of a sample of the embeddings table (the encoder overwrites the vectors on every
   update, the initial state would otherwise be lost). It contains the PCA, the clusters, the novelty threshold, probe
   repos with their neighbors of the time, and a snapshot of the corpus quality.
2. **Window**: the *new* repos (absent from the baseline) over the last `WINDOW_DAYS` days.
3. **Comparison**: the window is compared with the reference using several metrics, **calibrated** on what is normal
   when there is no drift (see below).
4. **Results**: one row per metric and per run in `analyzer.metrics`, with a status `ok` / `warning` /
   `alert` and, when possible, an interpretation in English in `runs.summary`.

```
github.repositories / github.readmes / embedding.repo_embeddings   (read-only)
                         │
                   GitRepoAnalyzer
                         │
analyzer.baselines · runs · metrics · seen · users   (write, new tables)
                         │
              API  /health  /status  /drift/*  /analyze  /baseline  /auth/*   ──►  Angular website
```

---

## The four monitored layers

| Layer | What is looked at | Why |
|---|---|---|
| **Quality** (`quality`) | embedding coverage, stale vectors, duplicate texts, missing descriptions / topics / READMEs (gap to the baseline), encoder lag on the window | catches most real incidents at almost no cost |
| **Encoder** (`encoder`) | for repos with an **unchanged** `text_hash`, did the vector move? | if so, the model or the preprocessing changed: this is not data drift, and the rest is no longer interpretable |
| **Inputs** (`inputs`) | stars, README / description length, number of topics (KS); languages, creation year (JS) | a change in the raw data often explains a change in embeddings |
| **Embeddings** (`embeddings`, `embeddings_matched`, `novelty`) | see below | the vector space itself |
| **Recommendations** (`recommendation`) | for 50 probe repos, share of their original neighbors still in the top 10 | the measure closest to real impact (there is no ground truth) |

### Metrics on the embeddings

| Metric | Measures | Reading |
|---|---|---|
| `centroid_shift` | 1 − cos(mean A, mean B) | overall shift |
| `frechet` | Fréchet distance (mean + covariance, in the PCA space) | change in the shape of the cloud |
| `mmd2` | unbiased MMD², RBF kernel | very sensitive to subtle drifts |
| `c2st_auc` | AUC of a "reference vs current" classifier (0.5 = indistinguishable) | says whether the two populations are separable |
| `sliced_w1` | Wasserstein-1 averaged over the PCA axes (in standard deviations of the reference) | by how much the distribution has to be "moved", on average |
| `cluster_js` | Jensen-Shannon between the shares of the 64 reference clusters | **interpretable**: the detail lists the clusters that changed, with their topics |
| `novelty_rate` | share of points farther from their centroid than the reference 99th percentile (expected ≈ 1%) | novelty |
| `emerging_clusters` | HDBSCAN on the "out-of-reference" points, then extension of the groups found | a new topic appears; the detail gives size, topics, examples |

Kullback-Leibler divergence is not used directly: it cannot be computed in 768 dimensions. It is replaced
by Jensen-Shannon (symmetric, bounded, defined even if a cluster is empty) on the distribution over clusters.

### Metrics on the raw inputs (`inputs`)

For each variable (stars, README length, description length, number of topics, language, creation year): **KS**
(`ks_*`, maximum gap between the cumulative distributions), **PSI** (`psi_*`, population stability index, deciles of
the reference) and **Wasserstein-1** (`w1_*`, transport distance; in log1p for heavy-tailed quantities), plus
**Jensen-Shannon** for the language and the year (`js_*`). Like all metrics, they are judged against the
sampling noise (null distribution), not by fixed thresholds (the PSI 0.1 / 0.25 benchmark is shown for information in
the interface).

### Two comparisons: raw and "at equal popularity"

The collector walks through GitHub by **stars** tiers. The repos that arrive afterwards typically have few stars, and
popularity influences content. Each window is therefore compared in two ways:

* `embeddings`: raw;
* `embeddings_matched`: the window is subsampled so that, in each stars bin, it has the same
  distribution as the reference.

Reading: raw **only** → collector effect (popularity mix), not a change of content; raw **and**
matched → the content of the repos really changes. The run's interpretation says so explicitly.

---

## Calibration and thresholds

A metric has no universal threshold: its "normal" value depends on the sample size and on the data. It is therefore
calibrated **empirically**: 20 disjoint pairs drawn from the reference (which follow the same distribution by
construction) give the distribution of the metric **without drift**. The observed value is then converted into an
approximate p-value (Gamma distribution fitted on these 20 values): `warning` if p < 1e-3, `alert` if p < 1e-5, and never an alert as long
as the value stays within the range observed under H0.

Why not a simple z-score? These metrics are asymmetric quadratic deviations; measured by simulation, a Gaussian
z-score triggers a warning in ~19% of runs **with no drift at all**.

**What was measured** (Monte-Carlo simulation, synthetic data, 300 windows without drift, 60 with a deliberately
moderate drift, 500 repos per sample):

| Rule | Run without drift with ≥ 1 warning | with ≥ 1 alert | Moderate drift detected |
|---|---|---|---|
| z-score (discarded) | 18.7% | 1.0% | 63% |
| **Gamma p < 1e-3 / 1e-5 (retained)** | **4.7%** | **0.7%** | 45% |

In other words: ~1 false warning every 3 weeks with a daily run, and a weak drift on a small sample
is only detected one time in two. Marked drifts (p ≈ 1e-10 and below in the test scenarios) are no
problem. These figures depend on the dataset: **to be redone on the real corpus**.

---

## Window: why `first_seen` (WINDOW_AXIS)

We need to know when a repo **really arrived** in the corpus. The existing columns do not allow it:

* `github.repositories.collected_at` is **rewritten on every update** by the collector's UPSERT
  (`collected_at = CURRENT_TIMESTAMP` in `ON CONFLICT DO UPDATE`): it says "the last time the collector saw it".
* `repo_embeddings.embedded_at` is **touched up** by the encoder (`now()` on every re-encoding, and even without change,
  so as not to reprocess the repo on every pass).

The analyzer therefore keeps its own registry, `analyzer.seen`: at each scan (every hour), the encoded
repos it had never seen receive a first-appearance date. When a baseline is created, everything already encoded
is marked `initial` and is never counted as new, including the repos that arrived under a previous baseline
(a new baseline therefore starts from an empty window). The window = repos that appeared less than
`WINDOW_DAYS` days ago. Consequence: the date precision is that of the scan (1 h), and **no data is counted
before the baseline is created**.

| Axis | Window repos | Answers |
|---|---|---|
| `first_seen` (default) | encoded for the first time during the window | "is what the recommendation engine receives changing?" |
| `created_at` | created on GitHub during the window | "is the GitHub ecosystem evolving?" (biased toward small repos) |

---

## Deployment

Everything goes through **GitRepoSetup**: the analyzer runs no DDL and creates no role. Two files (in `setup/`)
are added to its repository:

| File to copy | In GitRepoSetup | Role |
|---|---|---|
| `setup/init-scripts/04_schema_analyzer.sql` | `app/init-scripts/` | `analyzer` schema and its 6 tables (idempotent) |
| `setup/init-users/40_analyzer_user.py` | `app/init-users/` | the analyzer's role, minimal privileges |

Privileges of the role, using only the functions of `_role_utils.py`: read-only on the `github` and `embedding` schemas,
`SELECT/INSERT/UPDATE/DELETE` on the `analyzer` schema; no DDL, no access to `monitoring` or `public`. Setup's variables are `ANALYZER_DB_USER` and `ANALYZER_DB_PASSWORD` (see
`setup/README.md` for the additions to its `docker-compose.yml`, including the analyzer service).

**1.** Copy the two files into GitRepoSetup, add the two variables to `gitreporeco-setup`, publish a new
version of its image and restart the stack: `gitreporeco-setup` creates the schema and the role (it is replayed at each
start, both files are idempotent).

**2. Analyzer settings**: only `ANALYZER_DB_USER` and `ANALYZER_DB_PASSWORD`. Everything else has a default
consistent with GitRepoSetup (host `postgres`, database `github_data`, table `embedding.repo_embeddings`).

**3. Run**: `docker compose up --build -d analyzer` (or the service added to Setup's compose). The container joins the
`gitreporeco-net` network and is published on the host port `ANALYZER_PORT` (8001 by default, 8000 being taken).

The service **starts even if the database is not ready** (Setup not yet updated, missing privileges): `/health` answers
200, `GET /status` details what is missing, the scheduler waits and activates by itself as soon as Setup has done its job.
It never writes to `github.*`, `monitoring` or the embeddings table.

**4. First baseline**: automatic (`AUTO_BASELINE=1`), but **only when 95% of the repos are encoded**
(`MIN_BASELINE_COVERAGE`): freezing a half-encoded corpus would make the end of the encoder's backfill look like
drift. As long as the encoder has not finished, the scheduler retries every hour and `GET /status` says why.
The remaining repos (< 5%) will be counted as new when the encoder processes them: a slight bias, to keep in mind on
the first runs. `POST /baseline` (administrator) forces or rebuilds it. After that the scheduler analyzes every
day (`ANALYZE_INTERVAL`); `POST /analyze` launches one on demand.

**Rebuild the baseline** when the encoder changes (model, `MAX_SEQ_LENGTH`, `README_MAX_CHARS`, `clean_readme`…).
The analyzer reports it (`encoder.same_text_changed_share`) and refuses to run if `MODEL_NAME` no longer matches the
baseline. It never rebuilds a baseline by itself if one is already active: a drift must not be
silently "absorbed".

### Safeguards on the shared database

* Each connection carries `statement_timeout` (15 min for an analysis, 15 s for an HTTP route), `lock_timeout` (5 s) and
  `idle_in_transaction_session_timeout`, and an `application_name` visible in `pg_stat_activity`.
* A single analysis at a time; after a failure, the scheduler waits 1 h before retrying.
* **A single uvicorn worker** is required (the lock and the scheduler live in the process); this is the image's setting.
* On restart, runs left as "running" are closed as failed.

## API

| Route | Access | Role |
|---|---|---|
| `GET /health` | open | 200 if the service answers and the database is reachable (Docker healthcheck) |
| `GET /status` | read | database readiness (and what is missing), active baseline, latest run, running task |
| `GET /drift/latest` | read | latest run: summary, interpretation in English, all the metrics |
| `GET /drift/history?limit=30` | read | list of runs (overall status, counters) |
| `GET /drift/runs/{id}` | read | a specific run |
| `GET /drift/metrics/{scope}/{name}` | read | evolution of a metric (curve) |
| `GET /drift/baselines` | read | recorded baselines |
| `POST /analyze` | **admin** | starts an analysis in the background (202 + job) |
| `POST /baseline` | **admin** | `{"name": "...", "force": false}`: learns and activates a baseline (202 + job) |
| `GET /jobs`, `GET /jobs/{id}` | logged in | tracking of the tasks (`running`, `completed`, `refused`, `failed`) |
| `POST /auth/register` | open (`ALLOW_REGISTRATION`) | creates a `viewer` account |
| `POST /auth/login` | open | `{"username", "password"}` → `{"access_token", "token_type": "bearer", "expires_in", "user"}` |
| `GET /auth/me` | logged in | current account |

Interactive documentation: `/docs`. Reads are open like `/monitoring/*` of the main API; `PUBLIC_READ=0`
requires a token everywhere. The front sends `Authorization: Bearer <access_token>`; CORS allows `CORS_ORIGINS`
(website origins, without trailing slash).

### Accounts and security

* Accounts in `analyzer.users`. Passwords hashed with **scrypt** (standard library, random salt,
  constant-time comparison) — no bcrypt (frequent passlib/bcrypt conflicts, 72-byte limit).
* HS256 JWT tokens valid for `TOKEN_TTL_SECONDS` (12 h). The role is re-read from the database on every
  request: disabling an account or changing its role is immediate.
* The signing secret is generated at first startup and kept in `analyzer.settings` (tokens survive
  restarts); `AUTH_SECRET` (≥ 32 characters) replaces it if you prefer to provide it.
* Administrator: **without `ADMIN_USERNAME`, the first account created via `/auth/register` becomes administrator**, the
  following ones are `viewer` (startup reports it in the logs as long as there is none). So register right after
  deployment: as long as no administrator exists, the first comer becomes one. With `ADMIN_USERNAME` /
  `ADMIN_PASSWORD`, this account is created or resynchronized at each startup and registration only produces `viewer`s.
  Analyses and baselines are reserved to administrators because they load the shared database.
* After `LOGIN_MAX_FAILURES` failed logins (5 by default), the IP/account pair is locked for `LOGIN_LOCK_SECONDS` (5 min);
  nonexistent accounts cost the same computation time (no enumeration). This lock is in memory and does not
  protect against an attacker who changes IP: if the API is exposed as is, the reverse proxy can rate-limit `/auth/*`.
* As long as the `analyzer` schema does not exist, accounts and triggers answer 503 (and recover by themselves afterwards).

### Environment variables

| Variable | Default | Role |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD` | | **mandatory**: the analyzer's account (the compose feeds them from `ANALYZER_DB_USER` / `ANALYZER_DB_PASSWORD`); the password is never written to the logs |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB` | `postgres`, `5432`, `github_data` | like GitRepoSetup |
| `EMBEDDINGS_TABLE`, `MODEL_NAME` | `embedding.repo_embeddings`, `intfloat/multilingual-e5-base` | like GitRepoSetup and the encoder |
| `WINDOW_AXIS`, `WINDOW_DAYS` | `first_seen`, `7` | definition of the window |
| `MIN_WINDOW_SIZE` | `300` | below it, the distribution comparison is skipped (the rest is evaluated) |
| `EVAL_SIZE` | `2000` | size of the compared samples |
| `REFERENCE_SIZE`, `N_CLUSTERS`, `PCA_COMPONENTS` | `20000`, `64`, `64` | baseline (half training, half evaluation) |
| `MIN_BASELINE_COVERAGE` | `0.95` | share of encoded repos required to create a baseline |
| `NULL_REPS`, `P_WARN`, `P_ALERT` | `20`, `1e-3`, `1e-5` | calibration |
| `ANALYZE_INTERVAL`, `SEEN_SYNC_INTERVAL` | `86400`, `3600` | periodicity of the analysis and of the scan for new repos (`0` = scheduled analysis disabled) |
| `AUTO_BASELINE`, `SCHEDULER_ENABLED` | `1`, `1` | automatic first baseline (once 95% encoded), scheduler |
| `AUTH_SECRET`, `ADMIN_USERNAME`, `ADMIN_PASSWORD` | optional | authentication (see above) |
| `REGISTRATION_TOKEN_ADMIN`, `REGISTRATION_TOKEN_VIEWER` | optional | registration tokens (commas = several): the token sets the role of the created account; as soon as one is defined, `/auth/register` requires a token and "first account = admin" is disabled |
| `ALLOW_REGISTRATION`, `PUBLIC_READ`, `CORS_ORIGINS` | `1`, `1`, website origins | access |
| `DB_STATEMENT_TIMEOUT_MS`, `DB_API_STATEMENT_TIMEOUT_MS`, `DB_LOCK_TIMEOUT_MS` | `900000`, `15000`, `5000` | PostgreSQL safeguards |

---

## Using the results

Through the API (`GET /drift/latest`, `/drift/history`…), or directly in SQL:

```sql
-- Latest runs
SELECT id, started_at, status, n_window, summary->>'overall' AS overall FROM analyzer.runs ORDER BY id DESC LIMIT 10;

-- Metrics in alert for the latest run, with p-value
SELECT scope, name, value, status, details->>'p_value' AS p FROM analyzer.metrics
WHERE run_id = (SELECT max(id) FROM analyzer.runs) AND status <> 'ok' ORDER BY status, scope, name;

-- Evolution of a metric over time
SELECT r.window_end, m.value FROM analyzer.metrics m JOIN analyzer.runs r ON r.id = m.run_id
WHERE m.scope = 'embeddings_matched' AND m.name = 'mmd2' ORDER BY r.window_end;
```

---

## What is validated, and what is not

**Validated** (automated tests: 64, including the analysis, the API, the accounts, the role's minimal privileges and startup on a non-initialized database, run on PostgreSQL 16 + pgvector through GitRepoSetup's real `init_db.py`, all passing) on a
**synthetic** corpus: no drift (no alert over 3 draws replayed with the final rule, 0.7% false alerts in simulation), stars selection effect (correctly attributed to the
collector), content drift, emerging topic (the 144 injected repos are found, with the right topic), encoder
change (attributed to the encoder).

**Not validated**:

* **No test on the real corpus.** The thresholds, the sensitivity and the false-alert rate have to be measured on your
  data: run a few dry runs before relying on the alerts.
* **The Docker image was not built** (no Docker daemon in the development environment); only the
  `docker-compose.yml` was syntactically validated. The CI (`build-deploy-docker.yml`) will build it on the first push.
* The "equal popularity" comparison is skipped when the reference lacks repos in a stars bin
  (an `embeddings_matched.skipped` message says so). Likely on small references, less so with 10,000 points.
* An **encoder lag** (SYNC_INTERVAL of 7 days in its Dockerfile) removes repos from the window:
  `quality.window_unembedded_share` measures it.
* The stability of the recommendations mechanically drops as the corpus grows (new legitimate neighbors
  appear): `overlap_at_k` is a signal to follow over time, not an absolute alarm.
* **The two files for GitRepoSetup were only run on a test database** (with Setup's real `init_db.py`
  and its DDL), not on the real database. The Setup DDL used is that of the provided zip (`00` to `03`); a `04_migrations_legacy.sql`
  or other scripts absent from the zip were not seen.
* Without `ADMIN_USERNAME`, the first account created becomes administrator (see Accounts and security).
* Tokens cannot be revoked individually before expiry (disabling the account is enough, the account is re-read on
  every request). No tab in the Angular website yet: the API is ready.

## Development

```bash
pip install -r requirements-dev.txt
pytest                                   # unit tests; integration is skipped by default

# Integration + API: DISPOSABLE database with pgvector (the tests DESTROY the github, monitoring, embedding, analyzer schemas).
# They run GitRepoSetup's real init_db.py (tests/vendor_setup) + our 2 files; the analyzer connects with the
# limited role that results (POSTGRES_USER / POSTGRES_PASSWORD), the test admin prepares the database.
POSTGRES_HOST=localhost POSTGRES_DB=analyzer_test POSTGRES_USER=gitAnalyzer POSTGRES_PASSWORD=test \
SEED_POSTGRES_USER=postgres SEED_POSTGRES_PASSWORD=... ANALYZER_TEST_DESTROY_DB=1 pytest

# Demo without real data
python tools/seed_synthetic.py base --n 12000
python tools/seed_synthetic.py window --n 1200 --scenario emerging   # none | lowstars | drift | emerging
python tools/seed_synthetic.py encoder-change --noise 0.15
```

```
app/
├── main.py                       FastAPI API (routes, CORS, startup) — uvicorn main:app
├── auth.py                       accounts, scrypt, JWT tokens, brute-force protection
├── jobs.py · scheduler.py        one task at a time; hourly scan and daily analysis
├── healthcheck.py                Docker healthcheck
├── config.py                     environment variables
├── database/  connection · schema (check, never DDL) · queries · results · read_api · viz · profiles
├── drift/     structure (baseline) · metrics · calibration · emerging · sample
└── services/  baseline_service · analyzer_service · projection_service · cluster_labels
setup/                            2 files to copy into GitRepoSetup (04_schema_analyzer.sql, 40_analyzer_user.py) + README
tools/seed_synthetic.py           synthetic corpus generator (tests)
```

## Team

RepoReco project — AI Master (M2), Université du Mans. See the [GitRepoReco](https://github.com/GitRepoReco) organization.

## Visualization: UMAP projection of the embeddings

A job (`POST /viz/projection`, administrator) projects **all** the embeddings with UMAP, **once in 2D and once in 3D** (`PROJECTION_DIMS`,
default `2,3`): the clustering and the cluster names are computed once and shared, so a cluster has the same name in both views. The 2D
projection is saved as soon as it is computed (the 3D one follows). A 3D UMAP is not a 2D one with one more axis, hence two stored projections;
the site's 2D/3D slider switches between them. The vectors are read in batches of 2,000 and immediately reduced into the active baseline's 64-dimension PCA, then
discarded: 150,000 repos fit in ~40 MB
(safeguard `PROJECTION_MAX_POINTS`, sampled beyond it). Measured UMAP duration on 150,000 points × 64 dimensions: ~2 min
on 2 cores (numba JIT included). The result is written **only once, in a single transaction**, to
`analyzer.projections` / `analyzer.projection_points`; only the latest `PROJECTION_KEEP` projections **of each dimension** are kept.

`GET /viz/points`, `/viz/clusters` and `/viz/names` take `?dims=2|3` (default: the latest 2D one, else the latest of any dimension; 404 if that
dimension has not been computed). 3D points carry a `z` column and 3D clusters a `z` position. `GET /viz/status` returns `projection` (default) and
`projections` (`{"2": …, "3": …}`). Duration: about twice that of a 2D-only job (one UMAP per dimension).

**Clusters and names of the map.** The 64 data-drift clusters are too coarse for a map ("python · machine-learning"
comes back everywhere). The projection therefore does its own, finer grouping: mini-batch KMeans in the PCA space, with
~1 cluster per 700 repos (from 12 to 300; `PROJECTION_CLUSTERS` to fix it). Each cluster is named the way BERTopic does it,
by its most **distinctive** words (c-TF-IDF) rather than the most frequent ones: each repo is a "document" (GitHub
topics, name words, description + bigrams, cleaned beginning of the README — `LABEL_README_CHARS`, 600; 0 = no README), each
term counting once per repo. The vocabulary is chosen on a sample (`LABEL_SAMPLE`, 30,000), then the counts are
made over all the repos in batches. The name is made of the 3 best terms that do not overlap (`label`), the map shows
the short 2-term version (`short`); two clusters never get the same name. `/viz/clusters` also returns `keywords`
(8 terms) and `examples` (the repos closest to the center). Measured overhead: ~0.6 ms per repo (~1.5 min for 150,000).
A projection has to be rerun to get the new names.

| Route | Access | Content |
|---|---|---|
| `GET /viz/status` | read | tables ready? latest projection, computation running |
| `GET /viz/clusters` | read | clusters: position, size, label, languages, examples; language vocabulary; bounds |
| `GET /viz/points` | read | all the points as columns (`ids, x, y, cluster, stars, lang, year`), gzip + ETag |
| `GET /viz/names` | read | full `owner/repo` names, aligned with `/viz/points` (for search) |
| `POST /viz/projection` | admin | starts the computation (202 + job) |

Database prerequisite: **`setup/init-scripts/05_schema_analyzer_viz.sql`** in GitRepoSetup (after `04_schema_analyzer.sql`).
No new role: the analyzer role already has DML privileges on the `analyzer` schema. These tables are deliberately outside
the `analysis_ready` check: if the file is not applied yet, drift and accounts work as before
and only `/viz/*` reports it (`GET /viz/status`, `problems`).

Optional variables: `PROJECTION_DIMS` (`2,3`; `2` or `3` to compute only one), `PROJECTION_NEIGHBORS` (15), `PROJECTION_MIN_DIST` (0.1),
`PROJECTION_MAX_POINTS` (400,000), `PROJECTION_KEEP` (2 per dimension), `PROJECTION_CLUSTERS` (0 = auto), `LABEL_README_CHARS` (600), `LABEL_SAMPLE` (30,000), `PROJECTION_INTERVAL` (0 = manual computation only; otherwise
seconds between two scheduled projections).

## GitHub profiles

An administrator can request the synchronization of a GitHub profile (name, `@name` or `https://github.com/name` link):

| Route | Privilege | Role |
|---|---|---|
| `POST /profiles` `{"login": "..."}` | administrator | records the request (202). A request already pending or running for this login is returned as is (`created: false`). |
| `GET /profiles` | read | synchronized profiles (number of repos, latest request) and running requests |
| `GET /profiles/{login}` | read | profile, number of repos per link (`starred`, `owned`, `watching`) and latest request; 404 if unknown |

The analyzer **only** creates the request and reads its state in the `profiles` schema (GitRepoSetup: `05_schema_profiles.sql`):
the collector processes it (fetches the account's repos, writes them to `github.repositories` / `github.readmes` and fills
`profiles.profile_repos`), then the encoder vectorizes them. Request statuses: `pending` → `running` → `done` or `failed`.
As with the visualization, these tables condition neither drift nor accounts: if they are missing, `POST /profiles` answers 409
saying so and `GET /status` reports `profiles_ready: false`. Optional variable: `PROFILE_MAX_REPOS` (50, cap 100) = repos
fetched per profile, copied into each request.

Privileges of the `github_analyzer` role on `profiles`: `SELECT`, `INSERT`, `UPDATE` on the whole schema (`grant_schema_read_insert` function
of GitRepoSetup), never `DELETE` or DDL.
