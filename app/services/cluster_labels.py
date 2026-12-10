"""Noms de clusters pour la carte : mots les plus DISTINCTIFS de chaque groupe (c-TF-IDF, comme BERTopic).

Les clusters du data drift (64, nommés par leurs topics GitHub dominants) sont trop grossiers et trop redondants pour une
carte : « python · machine-learning · deep-learning » revient sur dix groupes. Ici on regroupe plus finement et on
nomme chaque groupe par ce qui le distingue des autres :

- un « document » par repo = ses topics GitHub, les mots de son nom, de sa description et du début de son README
  (+ bigrammes de la description) ; chaque terme compte une fois par repo, pour qu'un README bavard ne domine pas ;
- c-TF-IDF (BERTopic) : score(t, c) = tf(t, c) * log(1 + A / f(t)), où tf est la fréquence du terme dans le cluster,
  f(t) sa fréquence dans tous les clusters et A le nombre moyen de termes par cluster ;
- étiquette = les 3 meilleurs termes qui ne se recouvrent pas ; deux clusters n'ont jamais la même étiquette.

Mémoire : on ne garde que la matrice clusters x vocabulaire (~200 x 50 000 flottants), le texte est lu par lots."""
import re
from collections import Counter
from typing import Iterable

import numpy as np
from scipy import sparse

_WORD = re.compile(r"[a-zà-öø-ÿ][a-zà-öø-ÿ0-9+#.]*(?:-[a-zà-öø-ÿ0-9+#.]+)*")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_CODE = re.compile(r"```.*?```|`[^`]*`", re.S)
_HTML = re.compile(r"<[^>]+>")
_SPLIT_NAME = re.compile(r"[-_./\s]+|(?<=[a-z])(?=[A-Z])")

# Mots sans valeur pour distinguer un sujet (anglais + français + vocabulaire GitHub générique)
_STOP = set("""
a about above after all also am an and any are as at be been being below but by can could did do does doing done down during each
few for from further had has have having he her here hers him his how i if in into is it its just me more most my no nor not now of
off on once only or other our out over own same she should so some such than that the their them then there these they this those
through to too under until up us very was we were what when where which while who whom why will with would you your yours
via etc eg ie vs per within without across among using use used uses based make makes made get gets getting set sets new
simple easy fast lightweight small tiny minimal basic quick first second one two three
au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me même mes moi mon ne nos notre nous on ou par
pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous est sont être avoir fait faire
github gitlab repo repos repository repositories project projects code source open opensource open-source readme license licence
licensed mit apache gpl bsd copyright version versions release releases install installation installing usage example examples
demo demos docs doc documentation guide tutorial getting started contributing contribute contributors contributor author authors
build builds built badge badges status table contents content feature features support supports supported app application
applications tool tools library libraries lib libs package packages module modules framework wrapper implementation implement
implementations implemented collection list lists awesome-list http https www com org net io html md png jpg svg gif img src href
see note notes todo wip work works working please thanks thank want need needs like many much well way ways thing things
""".split())
_STOP_BIGRAM_EDGE = _STOP | {"project", "code"}
MIN_TOKEN = 2


def _clean_markdown(text: str) -> str:
    text = _CODE.sub(" ", text)
    text = _MD_IMAGE.sub(" ", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    return _HTML.sub(" ", text)


def _words(text: str) -> list[str]:
    return [w.strip(".-+#") if len(w) > 3 else w for w in _WORD.findall(text.lower())]


def _keep(w: str) -> bool:
    return len(w) >= MIN_TOKEN and w not in _STOP and not w.isdigit() and not re.fullmatch(r"[\d.+#-]+", w)


def repo_terms(full_name: str, topics: Iterable[str] | None, description: str | None, readme_head: str | None,
               language: str | None = None) -> set[str]:
    """Termes d'un repo (unigrammes + bigrammes de description), chacun une seule fois."""
    terms: set[str] = set()
    for t in topics or []:
        t = (t or "").lower().strip()
        if t and t not in _STOP and len(t) >= MIN_TOKEN:
            terms.add(t)
    name = full_name.split("/", 1)[-1]
    terms.update(w for w in (x.lower() for x in _SPLIT_NAME.split(name) if x) if _keep(w) and len(w) >= 3)
    for text, with_bigrams in ((description, True), (readme_head and _clean_markdown(readme_head), True)):
        if not text:
            continue
        toks = [w for w in _words(text)]
        kept = [w for w in toks if _keep(w)]
        terms.update(kept)
        if with_bigrams:
            for a, b in zip(toks, toks[1:]):
                if a not in _STOP_BIGRAM_EDGE and b not in _STOP_BIGRAM_EDGE and _keep(a) and _keep(b) and a != b:
                    terms.add(f"{a} {b}")
    if language and language.lower() not in ("unknown", "other"):
        terms.add(language.lower())
    return terms


def build_vocabulary(docs: Iterable[set[str]], max_terms: int = 60_000, min_df: int = 4) -> dict[str, int]:
    """Vocabulaire : les termes présents dans au moins `min_df` repos, les `max_terms` plus fréquents."""
    df: Counter[str] = Counter()
    for d in docs:
        df.update(d)
    common = [(t, c) for t, c in df.items() if c >= min_df]
    common.sort(key=lambda tc: (-tc[1], tc[0]))
    return {t: i for i, (t, _) in enumerate(common[:max_terms])}


def term_matrix(docs: list[set[str]], vocab: dict[str, int]) -> sparse.csr_matrix:
    """Matrice binaire repos x vocabulaire."""
    rows, cols = [], []
    for r, d in enumerate(docs):
        for t in d:
            j = vocab.get(t)
            if j is not None:
                rows.append(r)
                cols.append(j)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(docs), len(vocab)))


def cluster_term_counts(X: sparse.csr_matrix, cluster: np.ndarray, n_clusters: int) -> np.ndarray:
    """Nombre de repos de chaque cluster contenant chaque terme (clusters x vocabulaire, dense float32)."""
    member = sparse.csr_matrix((np.ones(len(cluster), dtype=np.float32), (cluster, np.arange(len(cluster)))),
                               shape=(n_clusters, len(cluster)))
    return np.asarray((member @ X).todense(), dtype=np.float32)


def ctfidf(counts: np.ndarray) -> np.ndarray:
    """c-TF-IDF de BERTopic : tf(t, c) * log(1 + A / f(t))."""
    totals = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    tf = counts / totals
    f = np.maximum(counts.sum(axis=0), 1.0)
    avg = float(counts.sum(axis=1).mean())
    return tf * np.log1p(avg / f)[None, :]


def _overlaps(term: str, chosen: list[str]) -> bool:
    """Un terme qui répète (ou est contenu dans) un terme déjà choisi n'apporte rien à l'étiquette."""
    tw = set(term.replace("-", " ").split())
    for c in chosen:
        cw = set(c.replace("-", " ").split())
        if tw <= cw or cw <= tw or term in c or c in term:
            return True
    return False


def _prefix_stem(a: str, b: str) -> bool:
    """« learning » / « learn » / « learner » : même radical (préfixe commun de 5 lettres)."""
    return len(a) >= 5 and len(b) >= 5 and a[:5] == b[:5]


def pick_terms(scores: np.ndarray, support: np.ndarray, inv_vocab: list[str], min_support: float, k: int = 8) -> list[str]:
    """Meilleurs termes d'un cluster, sans doublons de sens ; un terme doit couvrir au moins `min_support` repos du cluster."""
    order = np.argsort(-scores)[:200]
    chosen: list[str] = []
    for j in order:
        if scores[j] <= 0:
            break
        if support[j] < min_support:
            continue
        t = inv_vocab[j]
        if _overlaps(t, chosen) or any(_prefix_stem(t, c) for c in chosen if " " not in t and " " not in c):
            continue
        chosen.append(t)
        if len(chosen) == k:
            break
    return chosen


def label_clusters(counts: np.ndarray, sizes: np.ndarray, vocab: dict[str, int], n_label: int = 3, n_short: int = 2,
                   n_keywords: int = 8) -> list[dict]:
    """Pour chaque cluster : `label` (3 termes), `short` (2 termes, pour la carte), `keywords` (8 termes). Étiquettes uniques."""
    inv = [None] * len(vocab)
    for t, i in vocab.items():
        inv[i] = t
    scores = ctfidf(counts)
    out: list[dict] = []
    for c in range(counts.shape[0]):
        min_support = max(2.0, 0.03 * float(sizes[c]))
        kw = pick_terms(scores[c], counts[c], inv, min_support, n_keywords + 6)
        if not kw:                                                # cluster minuscule ou sans texte : on relâche le support
            kw = pick_terms(scores[c], counts[c], inv, 1.0, n_keywords + 6)
        out.append({"cluster": c, "keywords": kw})
    used: set[str] = set()
    for it in sorted(out, key=lambda d: -int(sizes[d["cluster"]])):          # les gros clusters choisissent leur nom en premier
        kw = it["keywords"]
        take = kw[:n_label]
        i = n_label
        while " · ".join(take) in used and i < len(kw):                    # collision : on remplace le dernier terme
            take = kw[:n_label - 1] + [kw[i]]
            i += 1
        label = " · ".join(take) if take else f"cluster {it['cluster']}"
        n = 2
        while label in used:
            label = f"{' · '.join(take) if take else 'cluster'} ({n})"
            n += 1
        used.add(label)
        it["label"] = label
        it["short"] = " · ".join(take[:n_short]) if take else label
        it["keywords"] = kw[:n_keywords]
    return out


def auto_cluster_count(n_points: int) -> int:
    """Une centaine de clusters pour ~70 000 repos : assez fin pour que les noms diffèrent, assez gros pour rester lisibles."""
    return int(min(300, max(12, round(n_points / 700))))

