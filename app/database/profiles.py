"""Profils GitHub saisis par un administrateur (schéma `profiles`, créé par GitRepoSetup : 05_schema_profiles.sql).

L'analyseur ne fait que CRÉER la demande et en lire l'état : c'est le collecteur qui récupère les repos du compte,
les écrit dans github.repositories / github.readmes et remplit profiles.profile_repos. L'encodeur les vectorise ensuite."""
import re
from typing import Any

from psycopg2.extras import RealDictCursor

import config as cfg

DBConn = Any

LOGIN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,38}$")          # identique à la contrainte CHECK du schéma
_URL_RE = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/([^/?#\s]+)", re.IGNORECASE)
RELATIONS = ("starred", "owned", "watching")


class InvalidLogin(ValueError):
    pass


def parse_login(text: str) -> str:
    """Nom d'utilisateur GitHub à partir d'un nom, d'un @nom ou d'un lien de profil (https://github.com/nom, avec ou sans
    chemin / paramètres). Retourne le login en minuscules ; lève InvalidLogin sinon."""
    value = (text or "").strip()
    match = _URL_RE.match(value)
    if match:
        value = match.group(1)
    elif "/" in value or value.lower().startswith(("http:", "https:")):
        raise InvalidLogin("Expected a GitHub username or a link like https://github.com/<username>.")
    value = value.lstrip("@").strip().lower()
    if not LOGIN_RE.match(value):
        raise InvalidLogin("Invalid GitHub username (letters, digits, '-' and '_' only, 39 characters max).")
    return value


def _request_row(row: dict | None) -> dict | None:
    if row is None:
        return None
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in dict(row).items()}


def create_request(conn: DBConn, login: str, requested_by: str | None) -> tuple[dict, bool]:
    """Crée une demande de synchronisation. S'il en existe déjà une en attente ou en cours pour ce login, la renvoie
    (created=False) au lieu d'en ajouter une seconde."""
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            "INSERT INTO profiles.requests (login, max_repos, requested_by) VALUES (%s, %s, %s) "
            "ON CONFLICT (login) WHERE status IN ('pending', 'running') DO NOTHING RETURNING *",
            (login, cfg.PROFILE_MAX_REPOS, requested_by))
        row = cur.fetchone()
        created = row is not None
        if row is None:
            cur.execute("SELECT * FROM profiles.requests WHERE login = %s AND status IN ('pending', 'running') "
                        "ORDER BY id DESC LIMIT 1", (login,))
            row = cur.fetchone()
    conn.commit()
    return _request_row(row), created


def latest_request(conn: DBConn, login: str) -> dict | None:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM profiles.requests WHERE login = %s ORDER BY id DESC LIMIT 1", (login,))
        return _request_row(cur.fetchone())


def get_profile(conn: DBConn, login: str) -> dict | None:
    """Profil synchronisé (nombre de repos par type de lien) et dernière demande ; None si ni l'un ni l'autre n'existe."""
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT login, display_name, avatar_url, html_url, synced_at FROM profiles.profiles WHERE login = %s",
                    (login,))
        profile = cur.fetchone()
        counts = {r: 0 for r in RELATIONS}
        if profile is not None:
            cur.execute("SELECT relation, count(*) AS n FROM profiles.profile_repos WHERE login = %s GROUP BY relation",
                        (login,))
            counts.update({row["relation"]: row["n"] for row in cur.fetchall()})
    request = latest_request(conn, login)
    conn.commit()
    if profile is None and request is None:
        return None
    return {"login": login, "profile": _request_row(profile),
            "repos": {**counts, "total": sum(counts.values())} if profile is not None else None,
            "request": request}


def list_profiles(conn: DBConn, limit: int = 100) -> tuple[list[dict], list[dict]]:
    """(profils connus, demandes en attente ou en cours). Profils : les plus récemment synchronisés d'abord, avec le nombre de repos."""
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            "SELECT p.login, p.display_name, p.avatar_url, p.html_url, p.synced_at, "
            "       (SELECT count(*) FROM profiles.profile_repos r WHERE r.login = p.login) AS n_repos, "
            "       q.id AS request_id, q.status AS request_status, q.message AS request_message "
            "FROM profiles.profiles p "
            "LEFT JOIN LATERAL (SELECT id, status, message FROM profiles.requests WHERE login = p.login "
            "                   ORDER BY id DESC LIMIT 1) q ON TRUE "
            "ORDER BY p.synced_at DESC LIMIT %s", (limit,))
        rows = [_request_row(r) for r in cur.fetchall()]
        cur.execute("SELECT * FROM profiles.requests WHERE status IN ('pending', 'running') ORDER BY id")
        active = [_request_row(r) for r in cur.fetchall()]
    conn.commit()
    return rows, active
