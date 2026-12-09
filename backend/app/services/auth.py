"""Sign-in with email + password (no email is sent), plus an optional emailed 6-digit code for people who prefer it and for password resets.
Passwords are stored only as salted scrypt hashes. Codes are stored only as keyed hashes, expire quickly, allow few attempts and are rate limited."""
import base64
import contextvars
import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import defaultdict, deque

import httpx

from .. import db
from ..config import settings

LOCAL_USER = {"id": "local", "email": "local@localhost", "name": "Local user"}
user_var = contextvars.ContextVar("user", default=None)
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")
_hits: dict = defaultdict(deque)
_lock = threading.Lock()


class AuthError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _hash(value: str) -> str:
    return hmac.new(settings.secret.encode(), value.encode(), hashlib.sha256).hexdigest()


def _limit(key: str, max_hits: int, window: float) -> bool:
    now = time.time()
    with _lock:
        q = _hits[key]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= max_hits:
            return False
        q.append(now)
        return True


def normalize_email(email: str) -> str:
    e = (email or "").strip().lower()
    if not EMAIL_RE.match(e):
        raise AuthError("Enter a valid email address.")
    allowed = [d.strip().lower() for d in settings.allowed_email_domains.split(",") if d.strip()]
    if allowed and e.split("@")[1] not in allowed:
        raise AuthError("Sign-in is limited to approved email domains.", 403)
    return e


def send_email(to: str, code: str, purpose: str = "signin") -> None:
    name = settings.brevo_sender_name
    what = {"reset": "password reset code", "signup": "verification code"}.get(purpose, "sign-in code")
    html = (f"<div style='font-family:Segoe UI,Arial,sans-serif;max-width:420px;margin:auto;padding:24px'>"
            f"<h2 style='margin:0 0 8px;color:#15171C'>{name}</h2><p style='color:#3e4c59'>Your {what} is:</p>"
            f"<p style='font-size:34px;letter-spacing:8px;font-weight:700;color:#E0491A;margin:12px 0'>{code}</p>"
            f"<p style='color:#667085;font-size:13px'>It expires in {settings.otp_ttl_minutes} minutes. If you did not ask for it, you can ignore this email.</p></div>")
    try:
        r = httpx.post("https://api.brevo.com/v3/smtp/email", timeout=15,
                       headers={"api-key": settings.brevo_api_key, "accept": "application/json", "content-type": "application/json"},
                       json={"sender": {"name": name, "email": settings.brevo_sender_email}, "to": [{"email": to}],
                             "subject": f"{code} is your {name} {what}", "htmlContent": html,
                             "textContent": f"Your {name} {what} is {code}. It expires in {settings.otp_ttl_minutes} minutes."})
    except httpx.HTTPError:
        raise AuthError("We could not reach the email service. Please try again in a moment.", 502)
    if r.status_code >= 300:
        raise AuthError("We could not send the email. Please check the address and try again.", 502)


def request_code(email: str, ip: str = "", purpose: str = "signin", payload: dict | None = None) -> dict:
    e = normalize_email(email)
    if not _limit(f"email:{e}", 4, 900) or not _limit(f"ip:{ip}", 20, 3600):
        raise AuthError("Too many attempts. Please wait a few minutes and try again.", 429)
    code = f"{secrets.randbelow(10 ** 6):06d}"
    db.execute("INSERT INTO login_codes(email, code_hash, expires_at, attempts, created_at, payload) VALUES(?,?,?,?,?,?) "
               "ON CONFLICT(email) DO UPDATE SET code_hash=excluded.code_hash, expires_at=excluded.expires_at, attempts=0, created_at=excluded.created_at, payload=excluded.payload",
               (e, _hash(e + code), time.time() + settings.otp_ttl_minutes * 60, 0, time.time(), db.dumps(payload) if payload else None))
    out = {"sent": True, "email": e, "expires_minutes": settings.otp_ttl_minutes}
    if settings.brevo_ready:
        send_email(e, code, purpose)
    elif settings.auth_dev_mode:
        print(f"[InsightForge] {purpose} code for {e}: {code}  (Brevo is not configured; development mode)", flush=True)
        out["dev_code"] = code
        out["dev_mode"] = True
    else:
        raise AuthError("Email delivery is not configured on this server, so codes cannot be sent.", 503)
    return out


def _consume_code(e: str, code: str) -> dict | None:
    """Check and use up the emailed code. Returns the pending sign-up details if the code was sent for one."""
    row = db.one("SELECT * FROM login_codes WHERE email=?", (e,))
    bad = AuthError("That code is not right, or it has expired. Request a new one.", 400)
    if not row or row["expires_at"] < time.time() or row["attempts"] >= 5:
        raise bad
    db.execute("UPDATE login_codes SET attempts=attempts+1 WHERE email=?", (e,))
    if not hmac.compare_digest(row["code_hash"], _hash(e + (code or "").strip())):
        raise bad
    db.execute("DELETE FROM login_codes WHERE email=?", (e,))
    return db.loads(row["payload"]) if row.get("payload") else None


def _public(user: dict) -> dict:
    return {"id": user["id"], "email": user["email"], "name": user["name"], "has_password": bool(user.get("password_hash"))}


def _create_user(e: str, name: str | None = None, password: str | None = None) -> dict:
    first_ever = db.one("SELECT COUNT(*) AS c FROM users")["c"] == 0
    uid = db.new_id("usr")
    db.execute("INSERT INTO users(id, email, name, created_at, last_login, password_hash) VALUES(?,?,?,?,?,?)",
               (uid, e, (name or "").strip()[:60] or e.split("@")[0], time.time(), time.time(), hash_password(password) if password else None))
    if first_ever:  # datasets made before sign-in existed belong to the first person who signs in
        db.execute("UPDATE datasets SET user_id=? WHERE user_id='local'", (uid,))
    return db.one("SELECT * FROM users WHERE id=?", (uid,))


def _start_session(user: dict) -> dict:
    db.execute("UPDATE users SET last_login=? WHERE id=?", (time.time(), user["id"]))
    token = secrets.token_urlsafe(32)
    db.execute("INSERT INTO sessions(token_hash, user_id, created_at, expires_at) VALUES(?,?,?,?)",
               (_hash(token), user["id"], time.time(), time.time() + settings.session_days * 86400))
    return {"token": token, "user": _public(user)}


def verify_code(email: str, code: str) -> dict:
    """Sign in (or sign up) with the emailed code."""
    e = normalize_email(email)
    pending = _consume_code(e, code)
    user = db.one("SELECT * FROM users WHERE email=?", (e,))
    if not user and pending:  # the code was for a sign-up: create the account with the name and password chosen then
        user = _create_user(e, pending.get("name"), None)
        db.execute("UPDATE users SET password_hash=? WHERE id=?", (pending["password_hash"], user["id"]))
        user = db.one("SELECT * FROM users WHERE id=?", (user["id"],))
    return _start_session(user or _create_user(e))


# ------------------------------------------------------------------------------------------ passwords
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(dk).decode()


def check_password(password: str, stored: str | None) -> bool:
    """Constant-time check. With no stored hash it still does the same work, so timing does not reveal which emails exist."""
    try:
        _, salt, want = (stored or _DUMMY).split("$")
        dk = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=2 ** 14, r=8, p=1, dklen=32)
        return hmac.compare_digest(dk, base64.b64decode(want)) and stored is not None
    except Exception:
        return False


_DUMMY = "scrypt$" + base64.b64encode(b"0" * 16).decode() + "$" + base64.b64encode(b"0" * 32).decode()


def validate_password(password: str, email: str = "") -> None:
    n = settings.password_min_length
    if len(password or "") < n:
        raise AuthError(f"Use at least {n} characters for your password.")
    if len(password) > 128:
        raise AuthError("That password is too long (128 characters at most).")
    if email and password.lower() in (email.lower(), email.split("@")[0].lower()):
        raise AuthError("Your password should not be your email address.")
    if len(set(password)) < 4:
        raise AuthError("Choose a less repetitive password.")


def register(email: str, password: str, name: str = "", ip: str = "") -> dict:
    """Start a sign-up. With email verification on (the default) nothing is created yet: a code is emailed, and the account only exists once
    that code is entered, so nobody can claim an address they do not own. The password is hashed straight away and held only as a hash."""
    e = normalize_email(email)
    if not _limit(f"reg:{ip}", 10, 3600):
        raise AuthError("Too many sign-up attempts from this network. Try again later.", 429)
    validate_password(password, e)
    if db.one("SELECT id FROM users WHERE email=?", (e,)):
        raise AuthError("An account with this email already exists. Sign in instead, or choose 'Forgot password' to set a new one.", 409)
    if not settings.signup_verify_email:
        return _start_session(_create_user(e, name, password))
    out = request_code(e, ip, "signup", {"name": (name or "").strip()[:60], "password_hash": hash_password(password)})
    out["verify"] = True
    return out


def verify_signup(email: str, code: str) -> dict:
    e = normalize_email(email)
    row = db.one("SELECT payload FROM login_codes WHERE email=?", (e,))
    if not row or not row.get("payload"):
        raise AuthError("That code is not right, or it has expired. Request a new one.", 400)
    return verify_code(e, code)


def login_password(email: str, password: str, ip: str = "") -> dict:
    e = normalize_email(email)
    if not _limit(f"pw:{e}", 8, 900) or not _limit(f"pwip:{ip}", 40, 900):
        raise AuthError("Too many sign-in attempts. Please wait a few minutes and try again.", 429)
    user = db.one("SELECT * FROM users WHERE email=?", (e,))
    if not check_password(password or "", (user or {}).get("password_hash")):
        raise AuthError("That email and password do not match. If you signed up with an emailed code and never set a password, choose 'Forgot password'.", 401)
    with _lock:
        _hits.pop(f"pw:{e}", None)
    return _start_session(user)


def reset_password(email: str, code: str, password: str) -> dict:
    """Forgot password: the emailed code proves the address, then the new password is set and every other session is signed out."""
    e = normalize_email(email)
    validate_password(password, e)
    _consume_code(e, code)
    user = db.one("SELECT * FROM users WHERE email=?", (e,)) or _create_user(e)
    db.execute("UPDATE users SET password_hash=? WHERE id=?", (hash_password(password), user["id"]))
    db.execute("DELETE FROM sessions WHERE user_id=?", (user["id"],))
    return _start_session(db.one("SELECT * FROM users WHERE id=?", (user["id"],)))


def change_password(user_id: str, current: str, new: str, keep_token: str = "") -> dict:
    u = db.one("SELECT * FROM users WHERE id=?", (user_id,))
    if not u:
        raise AuthError("Account not found.", 404)
    if not _limit(f"chg:{user_id}", 8, 900):
        raise AuthError("Too many attempts. Please wait a few minutes.", 429)
    if u.get("password_hash") and not check_password(current or "", u["password_hash"]):
        raise AuthError("Your current password is not right.", 400)
    validate_password(new, u["email"])
    db.execute("UPDATE users SET password_hash=? WHERE id=?", (hash_password(new), user_id))
    db.execute("DELETE FROM sessions WHERE user_id=? AND token_hash<>?", (user_id, _hash(keep_token)))  # sign out everywhere else
    return {"ok": True, "has_password": True}


def user_for_token(token: str | None) -> dict | None:
    if not token:
        return None
    s = db.one("SELECT * FROM sessions WHERE token_hash=?", (_hash(token),))
    if not s or s["expires_at"] < time.time():
        return None
    u = db.one("SELECT id, email, name, password_hash FROM users WHERE id=?", (s["user_id"],))
    if u:
        u = {**u, "has_password": bool(u.pop("password_hash"))}
    return u


def logout(token: str) -> None:
    db.execute("DELETE FROM sessions WHERE token_hash=?", (_hash(token),))


def delete_account(user_id: str) -> None:
    from . import datasets
    for d in db.query("SELECT id FROM datasets WHERE user_id=?", (user_id,)):
        datasets.delete_dataset(d["id"])
    db.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
    u = db.one("SELECT email FROM users WHERE id=?", (user_id,))
    if u:
        db.execute("DELETE FROM login_codes WHERE email=?", (u["email"],))
    db.execute("DELETE FROM users WHERE id=?", (user_id,))


def current_user() -> dict:
    return user_var.get() or LOCAL_USER
