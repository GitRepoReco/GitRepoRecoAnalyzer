# GitRepoReco Analyzer

Analyseur de données de **RepoReco** (recommandation de repos GitHub, M2 IA — Université du Mans). Il surveille la
table d'embeddings produite par [GitRepoRecoEncoder](https://github.com/GitRepoReco/GitRepoRecoEncoder) et détecte le
**data drift** : les repos qui arrivent aujourd'hui ressemblent-ils à ceux sur lesquels le système a été construit ?

C'est une **seconde API** du projet (FastAPI, port 8000 dans le conteneur, comme [GitRepoAPI](https://github.com/GitRepoReco/GitRepoAPI)) :
healthcheck, lecture des résultats, déclenchement d'une analyse à distance, comptes utilisateurs. Un planificateur interne
lance l'analyse tous les jours. Même base PostgreSQL que les autres services, **comptes existants** (aucun rôle créé),
résultats écrits dans un schéma dédié `analyzer`, créé par **GitRepoSetup**.

---

## Principe

1. **Baseline** : photographie figée d'un échantillon de la table d'embeddings (l'encodeur écrase les vecteurs à chaque
   mise à jour, l'état initial serait sinon perdu). Elle contient la PCA, les clusters, le seuil de nouveauté, des
   repos-sondes avec leurs voisins de l'époque, et un instantané de qualité du corpus.
2. **Fenêtre** : les repos *nouveaux* (absents de la baseline) sur les `WINDOW_DAYS` derniers jours.
3. **Comparaison** : la fenêtre est comparée à la référence avec plusieurs métriques, **calibrées** sur ce qui est normal
   quand il n'y a pas de dérive (voir plus bas).
4. **Résultats** : une ligne par métrique et par run dans `analyzer.metrics`, avec un statut `ok` / `warning` /
   `alert` et, quand c'est possible, une interprétation en français dans `runs.summary`.

```
github.repositories / github.readmes / embedding.repo_embeddings   (lecture seule)
                         │
                   GitRepoAnalyzer
                         │
analyzer.baselines · runs · metrics · seen · users   (écriture, tables neuves)
                         │
              API  /health  /status  /drift/*  /analyze  /baseline  /auth/*   ──►  site Angular
```

---

## Les quatre couches surveillées

| Couche | Ce qu'on regarde | Pourquoi |
|---|---|---|
| **Qualité** (`quality`) | couverture des embeddings, vecteurs périmés, doublons de texte, descriptions / topics / READMEs manquants (écart à la baseline), retard de l'encodeur sur la fenêtre | attrape la plupart des vrais incidents pour un coût quasi nul |
| **Encodeur** (`encoder`) | pour des repos au `text_hash` **inchangé**, le vecteur a-t-il bougé ? | si oui, le modèle ou le prétraitement a changé : ce n'est pas du drift des données, et le reste n'est plus interprétable |
| **Entrées** (`inputs`) | stars, longueur README / description, nombre de topics (KS) ; langages, année de création (JS) | un changement dans les données brutes explique souvent un changement d'embeddings |
| **Embeddings** (`embeddings`, `embeddings_matched`, `novelty`) | voir ci-dessous | l'espace vectoriel lui-même |
| **Recommandations** (`recommendation`) | pour 50 repos-sondes, part de leurs voisins d'origine encore dans le top-10 | la mesure la plus proche de l'impact réel (il n'y a pas de vérité terrain) |

### Métriques sur les embeddings

| Métrique | Mesure | Lecture |
|---|---|---|
| `centroid_shift` | 1 − cos(moyenne A, moyenne B) | déplacement global |
| `frechet` | distance de Fréchet (moyenne + covariance, dans l'espace PCA) | changement de forme du nuage |
| `mmd2` | MMD² non biaisé, noyau RBF | très sensible aux dérives subtiles |
| `c2st_auc` | AUC d'un classifieur « référence vs actuel » (0,5 = indiscernables) | dit si les deux populations sont séparables |
| `sliced_w1` | Wasserstein-1 moyenné sur les axes PCA (en écarts-types de la référence) | de combien il faut « déplacer » la distribution, en moyenne |
| `cluster_js` | Jensen-Shannon entre les parts des 64 clusters de référence | **interprétable** : le détail liste les clusters qui ont changé, avec leurs topics |
| `novelty_rate` | part des points plus loin de leur centroïde que le 99ᵉ percentile de référence (attendu ≈ 1 %) | nouveauté |
| `emerging_clusters` | HDBSCAN sur les points « hors référence », puis extension des groupes trouvés | un nouveau sujet apparaît ; le détail donne taille, topics, exemples |

La divergence de Kullback-Leibler n'est pas utilisée directement : elle n'est pas calculable en 768 dimensions. On la
remplace par Jensen-Shannon (symétrique, bornée, définie même si un cluster est vide) sur la répartition par clusters.

### Métriques sur les entrées brutes (`inputs`)

Pour chaque variable (stars, longueur du README, de la description, nombre de topics, langage, année de création) : **KS**
(`ks_*`, écart maximal entre les distributions cumulées), **PSI** (`psi_*`, indice de stabilité de population, déciles de
la référence) et **Wasserstein-1** (`w1_*`, distance de déplacement ; en log1p pour les grandeurs à queue lourde), plus
**Jensen-Shannon** pour le langage et l'année (`js_*`). Comme toutes les métriques, elles sont jugées par rapport au
bruit d'échantillonnage (loi nulle), pas par des seuils fixes (le repère PSI 0,1 / 0,25 est donné à titre indicatif dans
l'interface).

### Deux comparaisons : brute et « à popularité égale »

Le collecteur parcourt GitHub par tranches de **stars**. Les repos qui arrivent ensuite ont typiquement peu de stars, et
la popularité influence le contenu. Chaque fenêtre est donc comparée de deux façons :

* `embeddings` : brute ;
* `embeddings_matched` : la fenêtre est sous-échantillonnée pour avoir, dans chaque tranche de stars, la même
  répartition que la référence.

Lecture : brute **seulement** → effet du collecteur (mélange de popularité), pas un changement de contenu ; brute **et**
appariée → le contenu des repos change vraiment. L'interprétation du run le dit explicitement.

---

## Calibration et seuils

Une métrique n'a pas de seuil universel : sa valeur « normale » dépend de la taille d'échantillon et des données. On la
calibre donc **empiriquement** : 20 paires disjointes tirées dans la référence (qui suivent la même loi par
construction) donnent la loi de la métrique **sans dérive**. La valeur observée est ensuite convertie en p-value
approchée (loi Gamma ajustée sur ces 20 valeurs) : `warning` si p < 1e-3, `alert` si p < 1e-5, et jamais d'alerte tant
que la valeur reste dans la plage observée sous H0.

Pourquoi pas un simple z-score ? Ces métriques sont des écarts quadratiques asymétriques ; mesuré par simulation, un
z-score gaussien déclenche un warning dans ~19 % des runs **sans aucune dérive**.

**Ce qui a été mesuré** (simulation Monte-Carlo, données synthétiques, 300 fenêtres sans dérive, 60 avec une dérive
volontairement modérée, 500 repos par échantillon) :

| Règle | Run sans dérive avec ≥ 1 warning | avec ≥ 1 alerte | Dérive modérée détectée |
|---|---|---|---|
| z-score (écarté) | 18,7 % | 1,0 % | 63 % |
| **Gamma p < 1e-3 / 1e-5 (retenue)** | **4,7 %** | **0,7 %** | 45 % |

Autrement dit : ~1 faux warning toutes les 3 semaines en run quotidien, et une dérive faible sur un petit échantillon
n'est détectée qu'une fois sur deux. Les dérives marquées (p ≈ 1e-10 et moins dans les scénarios de test) ne posent pas
de problème. Ces chiffres dépendent du jeu de données : **à refaire sur le vrai corpus**.

---

## Fenêtre : pourquoi `first_seen` (WINDOW_AXIS)

Il faut savoir quand un repo est **réellement arrivé** dans le corpus. Les colonnes existantes ne le permettent pas :

* `github.repositories.collected_at` est **réécrit à chaque mise à jour** par l'UPSERT du collecteur
  (`collected_at = CURRENT_TIMESTAMP` dans `ON CONFLICT DO UPDATE`) : elle dit « dernière fois que le collecteur l'a vu ».
* `repo_embeddings.embedded_at` est **retouché** par l'encodeur (`now()` à chaque ré-encodage, et même sans changement,
  pour ne pas retraiter le repo à chaque passe).

L'analyseur tient donc son propre registre, `analyzer.seen` : à chaque relevé (toutes les heures), les repos
encodés qu'il n'avait jamais vus reçoivent une date de première apparition. À la création d'une baseline, tout ce qui
est déjà encodé est marqué `initial` et ne sera jamais compté comme nouveau, y compris les repos arrivés sous une baseline
précédente (une nouvelle baseline repart donc d'une fenêtre vide). La fenêtre = repos apparus depuis moins de
`WINDOW_DAYS` jours. Conséquence : la précision de la date est celle du relevé (1 h), et **aucune donnée n'est comptée
avant la création de la baseline**.

| Axe | Repos de la fenêtre | Répond à |
|---|---|---|
| `first_seen` (défaut) | encodés pour la première fois pendant la fenêtre | « ce que reçoit le moteur de recommandation change-t-il ? » |
| `created_at` | créés sur GitHub pendant la fenêtre | « l'écosystème GitHub évolue-t-il ? » (biaisé vers les petits repos) |

---

## Déploiement

Tout passe par **GitRepoSetup** : l'analyseur n'exécute aucun DDL et ne crée aucun rôle. Deux fichiers (dans `setup/`)
s'ajoutent à son dépôt :

| Fichier à copier | Dans GitRepoSetup | Rôle |
|---|---|---|
| `setup/init-scripts/04_schema_analyzer.sql` | `app/init-scripts/` | schéma `analyzer` et ses 6 tables (idempotent) |
| `setup/init-users/40_analyzer_user.py` | `app/init-users/` | rôle de l'analyseur, droits minimaux |

Droits du rôle, avec les seules fonctions de `_role_utils.py` : lecture seule sur les schémas `github` et `embedding`,
`SELECT/INSERT/UPDATE/DELETE` sur le schéma `analyzer` ; pas de DDL, pas d'accès à `monitoring` ni à `public`. Les variables de Setup sont `ANALYZER_DB_USER` et `ANALYZER_DB_PASSWORD` (voir
`setup/README.md` pour les ajouts à son `docker-compose.yml`, y compris le service de l'analyseur).

**1.** Copier les deux fichiers dans GitRepoSetup, ajouter les deux variables à `gitreporeco-setup`, publier une nouvelle
version de son image et relancer la stack : `gitreporeco-setup` crée le schéma et le rôle (il est rejoué à chaque
démarrage, les deux fichiers sont idempotents).

**2. Paramètres de l'analyseur** : uniquement `ANALYZER_DB_USER` et `ANALYZER_DB_PASSWORD`. Tout le reste a une valeur par
défaut cohérente avec GitRepoSetup (hôte `postgres`, base `github_data`, table `embedding.repo_embeddings`).

**3. Lancer** : `docker compose up --build -d analyzer` (ou le service ajouté au compose de Setup). Le conteneur rejoint le
réseau `gitreporeco-net` et est publié sur le port hôte `ANALYZER_PORT` (8001 par défaut, 8000 étant pris).

Le service **démarre même si la base n'est pas prête** (Setup pas encore mis à jour, droits manquants) : `/health` répond
200, `GET /status` détaille ce qui manque, le planificateur attend et s'active tout seul dès que Setup a fait son travail.
Il n'écrit jamais dans `github.*`, `monitoring` ni dans la table d'embeddings.

**4. Première baseline** : automatique (`AUTO_BASELINE=1`), mais **seulement quand 95 % des repos sont encodés**
(`MIN_BASELINE_COVERAGE`) : figer un corpus à moitié encodé ferait apparaître la fin du backfill de l'encodeur comme de la
dérive. Tant que l'encodeur n'a pas fini, le planificateur réessaie toutes les heures et `GET /status` indique pourquoi.
Les repos restants (< 5 %) seront comptés comme nouveaux quand l'encodeur les traitera : léger biais, à garder en tête sur
les premiers runs. `POST /baseline` (administrateur) la force ou la reconstruit. Ensuite le planificateur analyse tous les
jours (`ANALYZE_INTERVAL`) ; `POST /analyze` en lance une à la demande.

**Reconstruire la baseline** quand l'encodeur change (modèle, `MAX_SEQ_LENGTH`, `README_MAX_CHARS`, `clean_readme`…).
L'analyseur le signale (`encoder.same_text_changed_share`) et refuse de tourner si `MODEL_NAME` ne correspond plus à la
baseline. Il ne reconstruit jamais une baseline tout seul si une est déjà active : une dérive ne doit pas être
« absorbée » silencieusement.

### Garde-fous sur la base partagée

* Chaque connexion porte `statement_timeout` (15 min pour une analyse, 15 s pour une route HTTP), `lock_timeout` (5 s) et
  `idle_in_transaction_session_timeout`, et un `application_name` repérable dans `pg_stat_activity`.
* Une seule analyse à la fois ; après un échec, le planificateur attend 1 h avant de réessayer.
* Il faut **un seul worker uvicorn** (le verrou et le planificateur vivent dans le processus) ; c'est le réglage de l'image.
* Au redémarrage, les runs restés « running » sont clos en échec.

## API

| Route | Accès | Rôle |
|---|---|---|
| `GET /health` | ouvert | 200 si le service répond et la base est joignable (healthcheck Docker) |
| `GET /status` | lecture | préparation de la base (et ce qui manque), baseline active, dernier run, traitement en cours |
| `GET /drift/latest` | lecture | dernier run : résumé, interprétation en français, toutes les métriques |
| `GET /drift/history?limit=30` | lecture | liste des runs (statut global, compteurs) |
| `GET /drift/runs/{id}` | lecture | un run précis |
| `GET /drift/metrics/{scope}/{name}` | lecture | évolution d'une métrique (courbe) |
| `GET /drift/baselines` | lecture | baselines enregistrées |
| `POST /analyze` | **admin** | lance une analyse en arrière-plan (202 + job) |
| `POST /baseline` | **admin** | `{"name": "...", "force": false}` : apprend et active une baseline (202 + job) |
| `GET /jobs`, `GET /jobs/{id}` | connecté | suivi des traitements (`running`, `completed`, `refused`, `failed`) |
| `POST /auth/register` | ouvert (`ALLOW_REGISTRATION`) | crée un compte `viewer` |
| `POST /auth/login` | ouvert | `{"username", "password"}` → `{"access_token", "token_type": "bearer", "expires_in", "user"}` |
| `GET /auth/me` | connecté | compte courant |

Documentation interactive : `/docs`. La lecture est ouverte comme `/monitoring/*` de l'API principale ; `PUBLIC_READ=0`
exige un jeton partout. Le front envoie `Authorization: Bearer <access_token>` ; le CORS autorise `CORS_ORIGINS`
(origines du site, sans barre finale).

### Comptes et sécurité

* Comptes dans `analyzer.users`. Mots de passe hachés avec **scrypt** (bibliothèque standard, sel aléatoire,
  comparaison en temps constant) — pas de bcrypt (conflits fréquents passlib/bcrypt, limite de 72 octets).
* Jetons JWT HS256 valables `TOKEN_TTL_SECONDS` (12 h). Le rôle est relu en base à chaque
  requête : désactiver un compte ou changer son rôle est immédiat.
* Le secret de signature est généré au premier démarrage et conservé dans `analyzer.settings` (les jetons survivent aux
  redémarrages) ; `AUTH_SECRET` (≥ 32 caractères) le remplace si on préfère le fournir.
* Administrateur : **sans `ADMIN_USERNAME`, le premier compte créé via `/auth/register` devient administrateur**, les
  suivants sont des `viewer` (le démarrage le signale dans les logs tant qu'il n'y en a aucun). S'inscrire donc dès le
  déploiement : tant qu'aucun administrateur n'existe, le premier venu le devient. Avec `ADMIN_USERNAME` /
  `ADMIN_PASSWORD`, ce compte est créé ou resynchronisé à chaque démarrage et l'inscription ne produit que des `viewer`.
  Analyses et baselines sont réservées aux administrateurs parce qu'elles sollicitent la base partagée.
* Après `LOGIN_MAX_FAILURES` échecs de connexion (5 par défaut), le couple IP/compte est verrouillé pendant `LOGIN_LOCK_SECONDS` (5 min) ;
  les comptes inexistants coûtent le même temps de calcul (pas d'énumération). Ce verrouillage est en mémoire et ne
  protège pas contre un attaquant qui change d'IP : si l'API est exposée telle quelle, le reverse proxy peut limiter `/auth/*`.
* Tant que le schéma `analyzer` n'existe pas, comptes et déclenchements répondent 503 (et se rétablissent seuls ensuite).

### Variables d'environnement

| Variable | Défaut | Rôle |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD` | | **obligatoires** : compte de l'analyseur (le compose les alimente depuis `ANALYZER_DB_USER` / `ANALYZER_DB_PASSWORD`) ; le mot de passe n'est jamais écrit dans les logs |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB` | `postgres`, `5432`, `github_data` | comme GitRepoSetup |
| `EMBEDDINGS_TABLE`, `MODEL_NAME` | `embedding.repo_embeddings`, `intfloat/multilingual-e5-base` | comme GitRepoSetup et l'encodeur |
| `WINDOW_AXIS`, `WINDOW_DAYS` | `first_seen`, `7` | définition de la fenêtre |
| `MIN_WINDOW_SIZE` | `300` | en dessous, la comparaison de distributions est ignorée (le reste est évalué) |
| `EVAL_SIZE` | `2000` | taille des échantillons comparés |
| `REFERENCE_SIZE`, `N_CLUSTERS`, `PCA_COMPONENTS` | `20000`, `64`, `64` | baseline (moitié apprentissage, moitié évaluation) |
| `MIN_BASELINE_COVERAGE` | `0.95` | part de repos encodés exigée pour créer une baseline |
| `NULL_REPS`, `P_WARN`, `P_ALERT` | `20`, `1e-3`, `1e-5` | calibration |
| `ANALYZE_INTERVAL`, `SEEN_SYNC_INTERVAL` | `86400`, `3600` | périodicité de l'analyse et du relevé des nouveaux repos (`0` = analyse planifiée désactivée) |
| `AUTO_BASELINE`, `SCHEDULER_ENABLED` | `1`, `1` | première baseline automatique (une fois 95 % encodé), planificateur |
| `AUTH_SECRET`, `ADMIN_USERNAME`, `ADMIN_PASSWORD` | facultatifs | authentification (voir plus haut) |
| `REGISTRATION_TOKEN_ADMIN`, `REGISTRATION_TOKEN_VIEWER` | facultatifs | jetons d'inscription (virgules = plusieurs) : le jeton fixe le rôle du compte créé ; dès que l'un est défini, `/auth/register` exige un jeton et « premier compte = admin » est désactivé |
| `ALLOW_REGISTRATION`, `PUBLIC_READ`, `CORS_ORIGINS` | `1`, `1`, origines du site | accès |
| `DB_STATEMENT_TIMEOUT_MS`, `DB_API_STATEMENT_TIMEOUT_MS`, `DB_LOCK_TIMEOUT_MS` | `900000`, `15000`, `5000` | garde-fous PostgreSQL |

---

## Exploiter les résultats

Par l'API (`GET /drift/latest`, `/drift/history`…), ou directement en SQL :

```sql
-- Derniers runs
SELECT id, started_at, status, n_window, summary->>'overall' AS overall FROM analyzer.runs ORDER BY id DESC LIMIT 10;

-- Métriques en alerte du dernier run, avec p-value
SELECT scope, name, value, status, details->>'p_value' AS p FROM analyzer.metrics
WHERE run_id = (SELECT max(id) FROM analyzer.runs) AND status <> 'ok' ORDER BY status, scope, name;

-- Évolution d'une métrique dans le temps
SELECT r.window_end, m.value FROM analyzer.metrics m JOIN analyzer.runs r ON r.id = m.run_id
WHERE m.scope = 'embeddings_matched' AND m.name = 'mmd2' ORDER BY r.window_end;
```

---

## Ce qui est validé, et ce qui ne l'est pas

**Validé** (tests automatisés : 33, dont l'analyse, l'API, les comptes, les droits minimaux du rôle et le démarrage sur base non initialisée, exécutés sur PostgreSQL 16 + pgvector à travers le vrai `init_db.py` de GitRepoSetup, tous passants) sur un corpus
**synthétique** : aucune dérive (aucune alerte sur 3 tirages rejoués avec la règle finale, 0,7 % de fausses alertes en simulation), effet de sélection par stars (correctement attribué au
collecteur), dérive de contenu, sujet émergent (les 144 repos injectés sont retrouvés, avec le bon sujet), changement
d'encodeur (attribué à l'encodeur).

**Non validé** :

* **Aucun test sur le vrai corpus.** Les seuils, la sensibilité et le taux de fausses alertes sont à mesurer sur vos
  données : lancer quelques runs à blanc avant de se fier aux alertes.
* **L'image Docker n'a pas été construite** (pas de démon Docker dans l'environnement de développement) ; seul le
  `docker-compose.yml` a été validé syntaxiquement. La CI (`build-deploy-docker.yml`) la construira au premier push.
* La comparaison « à popularité égale » est ignorée quand la référence manque de repos dans une tranche de stars
  (un message `embeddings_matched.skipped` l'indique). Probable sur de petites références, moins avec 10 000 points.
* Un **retard de l'encodeur** (SYNC_INTERVAL de 7 jours dans son Dockerfile) retire des repos de la fenêtre :
  `quality.window_unembedded_share` le mesure.
* La stabilité des recommandations baisse mécaniquement quand le corpus grossit (de nouveaux voisins légitimes
  apparaissent) : `overlap_at_k` est un signal à suivre dans le temps, pas une alarme absolue.
* **Les deux fichiers pour GitRepoSetup n'ont été exécutés que sur une base de test** (avec le vrai `init_db.py` de Setup
  et son DDL), pas sur la vraie base. Le DDL de Setup utilisé est celui du zip fourni (`00` à `03`) ; un `04_migrations_legacy.sql`
  ou d'autres scripts absents du zip n'ont pas été vus.
* Sans `ADMIN_USERNAME`, le premier compte créé devient administrateur (voir Comptes et sécurité).
* Les jetons ne sont pas révocables individuellement avant expiration (désactiver le compte suffit, le compte est relu à
  chaque requête). Pas encore d'onglet dans le site Angular : l'API est prête.

## Développement

```bash
pip install -r requirements-dev.txt
pytest                                   # tests unitaires ; l'intégration est ignorée par défaut

# Intégration + API : base JETABLE avec pgvector (les tests DÉTRUISENT les schémas github, monitoring, embedding, analyzer).
# Ils exécutent le vrai init_db.py de GitRepoSetup (tests/vendor_setup) + nos 2 fichiers ; l'analyseur se connecte avec le
# rôle limité qui en résulte (POSTGRES_USER / POSTGRES_PASSWORD), l'admin de test prépare la base.
POSTGRES_HOST=localhost POSTGRES_DB=analyzer_test POSTGRES_USER=gitAnalyzer POSTGRES_PASSWORD=test \
SEED_POSTGRES_USER=postgres SEED_POSTGRES_PASSWORD=... ANALYZER_TEST_DESTROY_DB=1 pytest

# Démo sans vraies données
python tools/seed_synthetic.py base --n 12000
python tools/seed_synthetic.py window --n 1200 --scenario emerging   # none | lowstars | drift | emerging
python tools/seed_synthetic.py encoder-change --noise 0.15
```

```
app/
├── main.py                       API FastAPI (routes, CORS, démarrage) — uvicorn main:app
├── auth.py                       comptes, scrypt, jetons JWT, anti force brute
├── jobs.py · scheduler.py        un traitement à la fois ; relevé horaire et analyse quotidienne
├── healthcheck.py                healthcheck Docker
├── config.py                     variables d'environnement
├── database/  connection · schema (vérification, jamais de DDL) · queries · results · read_api
├── drift/     structure (baseline) · metrics · calibration · emerging · sample
└── services/  baseline_service · analyzer_service
setup/                            2 fichiers à copier dans GitRepoSetup (04_schema_analyzer.sql, 40_analyzer_user.py) + README
tools/seed_synthetic.py           générateur de corpus synthétique (tests)
```

## Équipe

Projet RepoReco — Master IA (M2), Université du Mans. Voir l'organisation [GitRepoReco](https://github.com/GitRepoReco).

## Visualisation : projection UMAP des embeddings

Un job (`POST /viz/projection`, administrateur) projette **tous** les embeddings en 2D (ou 3D, `PROJECTION_DIMS=3`) avec
UMAP. Les vecteurs sont lus par lots de 2 000, réduits tout de suite dans la PCA 64 dimensions de la baseline active et
écartés : 150 000 repos tiennent dans ~40 Mo
(garde-fou `PROJECTION_MAX_POINTS`, échantillon au-delà). Durée mesurée de l'UMAP sur 150 000 points × 64 dimensions : ~2 min
sur 2 cœurs (JIT numba compris). Le résultat est écrit **une seule fois, dans une transaction**, dans
`analyzer.projections` / `analyzer.projection_points` ; seules les `PROJECTION_KEEP` dernières projections sont conservées.

**Clusters et noms de la carte.** Les 64 clusters du data drift sont trop grossiers pour une carte (« python · machine-learning »
revient partout). La projection fait donc son propre regroupement, plus fin : KMeans par mini-lots dans l'espace PCA, avec
~1 cluster pour 700 repos (de 12 à 300 ; `PROJECTION_CLUSTERS` pour le fixer). Chaque cluster est nommé comme le fait BERTopic,
par ses mots les plus **distinctifs** (c-TF-IDF) plutôt que par les plus fréquents : chaque repo est un « document » (topics
GitHub, mots du nom, description + bigrammes, début du README nettoyé — `LABEL_README_CHARS`, 600 ; 0 = sans README), chaque
terme comptant une fois par repo. Le vocabulaire est choisi sur un échantillon (`LABEL_SAMPLE`, 30 000), puis les comptes sont
faits sur tous les repos par lots. Le nom est formé des 3 meilleurs termes qui ne se recouvrent pas (`label`), la carte affiche
la version courte à 2 termes (`short`) ; deux clusters n'ont jamais le même nom. `/viz/clusters` renvoie aussi `keywords`
(8 termes) et `examples` (les repos les plus proches du centre). Surcoût mesuré : ~0,6 ms par repo (~1,5 min pour 150 000).
Il faut relancer une projection pour obtenir les nouveaux noms.

| Route | Accès | Contenu |
|---|---|---|
| `GET /viz/status` | lecture | tables prêtes ? dernière projection, calcul en cours |
| `GET /viz/clusters` | lecture | clusters : position, taille, étiquette, langages, exemples ; vocabulaire des langages ; bornes |
| `GET /viz/points` | lecture | tous les points en colonnes (`ids, x, y, cluster, stars, lang, year`), gzip + ETag |
| `GET /viz/names` | lecture | noms complets `owner/repo`, alignés sur `/viz/points` (pour la recherche) |
| `POST /viz/projection` | admin | lance le calcul (202 + job) |

Prérequis base : **`setup/init-scripts/05_schema_analyzer_viz.sql`** dans GitRepoSetup (après `04_schema_analyzer.sql`).
Aucun nouveau rôle : le rôle analyzer a déjà les droits DML sur le schéma `analyzer`. Ces tables sont volontairement hors
du contrôle `analysis_ready` : si le fichier n'est pas encore appliqué, la dérive et les comptes fonctionnent comme avant
et seule `/viz/*` le signale (`GET /viz/status`, `problems`).

Variables facultatives : `PROJECTION_DIMS` (2), `PROJECTION_NEIGHBORS` (15), `PROJECTION_MIN_DIST` (0,1),
`PROJECTION_MAX_POINTS` (400 000), `PROJECTION_KEEP` (2), `PROJECTION_CLUSTERS` (0 = auto), `LABEL_README_CHARS` (600), `LABEL_SAMPLE` (30 000), `PROJECTION_INTERVAL` (0 = calcul manuel uniquement ; sinon
secondes entre deux projections planifiées).

## Profils GitHub

Un administrateur peut demander la synchronisation d'un profil GitHub (nom, `@nom` ou lien `https://github.com/nom`) :

| Route | Droit | Rôle |
|---|---|---|
| `POST /profiles` `{"login": "..."}` | administrateur | enregistre la demande (202). Une demande déjà en attente ou en cours pour ce login est renvoyée telle quelle (`created: false`). |
| `GET /profiles` | lecture | profils synchronisés (nombre de repos, dernière demande) et demandes en cours |
| `GET /profiles/{login}` | lecture | profil, nombre de repos par lien (`starred`, `owned`, `watching`) et dernière demande ; 404 si inconnu |

L'analyseur ne fait **que** créer la demande et en lire l'état dans le schéma `profiles` (GitRepoSetup : `05_schema_profiles.sql`) :
le collecteur la traite (récupère les repos du compte, les écrit dans `github.repositories` / `github.readmes` et remplit
`profiles.profile_repos`), puis l'encodeur les vectorise. Statuts d'une demande : `pending` → `running` → `done` ou `failed`.
Comme pour la visualisation, ces tables ne conditionnent ni la dérive ni les comptes : si elles manquent, `POST /profiles` répond 409
en le disant et `GET /status` indique `profiles_ready: false`. Variable facultative : `PROFILE_MAX_REPOS` (50, plafond 100) = repos
récupérés par profil, recopié dans chaque demande.

Droits du rôle `github_analyzer` sur `profiles` : `SELECT`, `INSERT`, `UPDATE` sur tout le schéma (fonction `grant_schema_read_insert`
de GitRepoSetup), jamais `DELETE` ni DDL.
