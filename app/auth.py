"""Comptes et jetons. Volontairement sans bcrypt (conflits passlib/bcrypt fréquents, limite de 72 octets) :

- mots de passe : scrypt de la bibliothèque standard (hashlib), sel aléatoire par compte, comparaison en temps constant ;
- jetons : JWT HS256 signés avec un secret (AUTH_SECRET s'il est défini, sinon généré au premier démarrage et conservé
  dans analyzer.settings), durée limitée, rôle relu en base à chaque requête
  (retirer un compte ou changer son rôle prend donc effet immédiatement) ;
- anti force brute : verrouillage temporaire par (IP, compte) après LOGIN_MAX_FAILURES échecs, en mémoire.
"""
import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
from typing import Any

import jwt
import psycopg2
from psycopg2 import errors

import config as cfg

DBConn = Any
ROLES = ("viewer", "admin")
_USERNAME_RE = re.compile(r"[A-Za-z0-9_.-]{3,32}")
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}     # ~16 Mo, ~50 ms ; maxmem relevé car OpenSSL borne à 32 Mo par défaut
_ALGORITHM = "HS256"
_DUMMY_HASH: str | None = None


class AuthError(Exception):
    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.message, self.status = message, status


_secret: str | None = None


def enabled() -> bool:
    return _secret is not None


def init_secret(conn: DBConn) -> bool:
    """Charge (ou crée une fois pour toutes) le secret de signature. False si la base n'est pas encore prête."""
    global _secret
    if len(cfg.AUTH_SECRET) >= 32:
        _secret = cfg.AUTH_SECRET
        return True
    try:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO analyzer.settings (key, value) VALUES ('auth_secret', %s) "
                        "ON CONFLICT (key) DO NOTHING", (secrets.token_urlsafe(48),))
            cur.execute("SELECT value FROM analyzer.settings WHERE key = 'auth_secret'")
            _secret = cur.fetchone()[0]
        conn.commit()
        return True
    except (errors.UndefinedTable, errors.InvalidSchemaName, errors.InsufficientPrivilege, errors.UndefinedColumn):
        conn.rollback()
        return False


def validate_credentials(username: str, password: str) -> None:
    if not _USERNAME_RE.fullmatch(username or ""):
        raise AuthError("Nom d'utilisateur invalide : 3 à 32 caractères parmi lettres, chiffres, _ . -", 422)
    if not (10 <= len(password or "") <= 128):
        raise AuthError("Mot de passe invalide : 10 à 128 caractères.", 422)


# --- mots de passe -----------------------------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, maxmem=64 * 1024 * 1024, dklen=32, **_SCRYPT)
    return "scrypt${n}${r}${p}${}${}".format(
        base64.b64encode(salt).decode(), base64.b64encode(digest).decode(), **_SCRYPT)


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(digest_b64)
        digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=int(n), r=int(r), p=int(p),
                                maxmem=64 * 1024 * 1024, dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, expected)


def _dummy_hash() -> str:
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
    return _DUMMY_HASH


# --- anti force brute --------------------------------------------------------------------------------------------

_failures: dict[tuple[str, str], list[float]] = {}
_failures_lock = threading.Lock()


def _check_not_locked(key: tuple[str, str]) -> None:
    now = time.time()
    with _failures_lock:
        recent = [t for t in _failures.get(key, []) if now - t < cfg.LOGIN_LOCK_SECONDS]
        _failures[key] = recent
        if len(recent) >= cfg.LOGIN_MAX_FAILURES:
            wait = int(cfg.LOGIN_LOCK_SECONDS - (now - recent[0])) + 1
            raise AuthError(f"Trop de tentatives échouées. Réessayer dans {wait} s.", 429)


def _record_failure(key: tuple[str, str]) -> None:
    with _failures_lock:
        _failures.setdefault(key, []).append(time.time())
        if len(_failures) > 10_000:                      # borne mémoire
            for k in [k for k, v in _failures.items() if not v or time.time() - v[-1] > cfg.LOGIN_LOCK_SECONDS]:
                _failures.pop(k, None)


# --- jetons ------------------------------------------------------------------------------------------------------

def create_token(user_id: int, username: str) -> tuple[str, int]:
    now = int(time.time())
    payload = {"sub": str(user_id), "usr": username, "iat": now, "exp": now + cfg.TOKEN_TTL_SECONDS}
    return jwt.encode(payload, _secret, algorithm=_ALGORITHM), cfg.TOKEN_TTL_SECONDS


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, _secret, algorithms=[_ALGORITHM], options={"require": ["exp", "sub"]})
    except jwt.PyJWTError:
        raise AuthError("Jeton invalide ou expiré.") from None


# --- comptes (analyzer.users) ---------------------------------------------------------------------------

def _user_row(row) -> dict | None:
    if row is None:
        return None
    return {"id": row[0], "username": row[1], "role": row[2], "is_active": row[3], "password_hash": row[4]}


def get_user_by_name(conn: DBConn, username: str) -> dict | None:
    with conn.cursor() as cur:
        cur.execute("SELECT id, username, role, is_active, password_hash FROM analyzer.users "
                    "WHERE lower(username) = lower(%s)", (username,))
        row = cur.fetchone()
    conn.commit()
    return _user_row(row)


def get_user_by_id(conn: DBConn, user_id: int) -> dict | None:
    with conn.cursor() as cur:
        cur.execute("SELECT id, username, role, is_active, password_hash FROM analyzer.users "
                    "WHERE id = %s", (user_id,))
        row = cur.fetchone()
    conn.commit()
    return _user_row(row)


def register(conn: DBConn, username: str, password: str, role: str = "viewer", first_admin: bool = False) -> dict:
    """Crée un compte. `first_admin=True` : le compte devient administrateur s'il n'en existe encore aucun
    (démarrage sans ADMIN_USERNAME)."""
    validate_credentials(username, password)
    if role not in ROLES:
        raise ValueError(role)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO analyzer.users (username, password_hash, role) VALUES (%s, %s, "
                "CASE WHEN %s AND NOT EXISTS (SELECT 1 FROM analyzer.users WHERE role = 'admin' AND is_active) "
                "THEN 'admin' ELSE %s END) RETURNING id, role",
                (username, hash_password(password), first_admin, role))
            user_id, final_role = cur.fetchone()
        conn.commit()
    except errors.UniqueViolation:
        conn.rollback()
        raise AuthError("Ce nom d'utilisateur existe déjà.", 409) from None
    return {"id": user_id, "username": username, "role": final_role}


def has_admin(conn: DBConn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT EXISTS (SELECT 1 FROM analyzer.users WHERE role = 'admin' AND is_active)")
        found = cur.fetchone()[0]
    conn.commit()
    return bool(found)


def login(conn: DBConn, username: str, password: str, client_ip: str) -> dict:
    key = (client_ip, (username or "").lower())
    _check_not_locked(key)
    user = get_user_by_name(conn, username or "")
    # Le calcul scrypt est fait même si le compte n'existe pas : même durée, pas d'énumération des comptes
    ok = verify_password(password or "", user["password_hash"] if user else _dummy_hash())
    if not (user and ok and user["is_active"]):
        _record_failure(key)
        raise AuthError("Identifiants incorrects.")
    with conn.cursor() as cur:
        cur.execute("UPDATE analyzer.users SET last_login_at = now() WHERE id = %s", (user["id"],))
    conn.commit()
    token, ttl = create_token(user["id"], user["username"])
    return {"access_token": token, "token_type": "bearer", "expires_in": ttl,
            "user": {"id": user["id"], "username": user["username"], "role": user["role"]}}


def ensure_admin(conn: DBConn) -> str:
    """Crée (ou remet à jour le mot de passe de) l'administrateur défini par ADMIN_USERNAME / ADMIN_PASSWORD."""
    if not cfg.ADMIN_USERNAME or not cfg.ADMIN_PASSWORD:
        return "non configuré"
    validate_credentials(cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD)
    existing = get_user_by_name(conn, cfg.ADMIN_USERNAME)
    if existing is None:
        register(conn, cfg.ADMIN_USERNAME, cfg.ADMIN_PASSWORD, role="admin")
        return "créé"
    if existing["role"] != "admin" or not verify_password(cfg.ADMIN_PASSWORD, existing["password_hash"]) \
            or not existing["is_active"]:
        with conn.cursor() as cur:
            cur.execute("UPDATE analyzer.users SET role = 'admin', is_active = TRUE, password_hash = %s "
                        "WHERE id = %s", (hash_password(cfg.ADMIN_PASSWORD), existing["id"]))
        conn.commit()
        return "mis à jour"
    return "inchangé"
