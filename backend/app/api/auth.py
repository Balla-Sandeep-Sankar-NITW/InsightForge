from fastapi import APIRouter, Body, Depends, HTTPException, Request

from ..config import settings
from ..services import auth
from .common import SafeRoute, require_user

router = APIRouter(route_class=SafeRoute, prefix="/api/auth", tags=["auth"])


def _fail(e: auth.AuthError):
    raise HTTPException(e.status, str(e))


@router.get("/config")
def config():
    return {"enabled": settings.auth_enabled, "email_delivery": settings.brevo_ready, "dev_mode": (not settings.brevo_ready) and settings.auth_dev_mode,
            "code_length": 6, "expires_minutes": settings.otp_ttl_minutes,
            "password_login": True, "signup_verify_email": settings.signup_verify_email, "min_password_length": settings.password_min_length, "email_code_login": settings.auth_email_code_login}


@router.post("/request-code")
def request_code(request: Request, body: dict = Body(...)):
    purpose = "reset" if body.get("purpose") == "reset" else "signin"
    if purpose == "signin" and not settings.auth_email_code_login:
        raise HTTPException(403, "Sign-in by emailed code is turned off. Use your password.")
    try:
        return auth.request_code(body.get("email", ""), _ip(request), purpose)
    except auth.AuthError as e:
        _fail(e)


def _ip(request: Request) -> str:
    return request.client.host if request.client else ""


@router.post("/register")
def register(request: Request, body: dict = Body(...)):
    try:
        return auth.register(body.get("email", ""), body.get("password", ""), body.get("name", ""), _ip(request))
    except auth.AuthError as e:
        _fail(e)


@router.post("/register/verify")
def register_verify(body: dict = Body(...)):
    try:
        return auth.verify_signup(body.get("email", ""), body.get("code", ""))
    except auth.AuthError as e:
        _fail(e)


@router.post("/login")
def login(request: Request, body: dict = Body(...)):
    try:
        return auth.login_password(body.get("email", ""), body.get("password", ""), _ip(request))
    except auth.AuthError as e:
        _fail(e)


@router.post("/reset-password")
def reset_password(body: dict = Body(...)):
    try:
        return auth.reset_password(body.get("email", ""), body.get("code", ""), body.get("password", ""))
    except auth.AuthError as e:
        _fail(e)


@router.post("/change-password")
def change_password(request: Request, body: dict = Body(...), user: dict = Depends(require_user)):
    h = request.headers.get("authorization", "")
    try:
        return auth.change_password(user["id"], body.get("current", ""), body.get("password", ""), h[7:] if h.lower().startswith("bearer ") else "")
    except auth.AuthError as e:
        _fail(e)


@router.post("/verify")
def verify(body: dict = Body(...)):
    try:
        return auth.verify_code(body.get("email", ""), body.get("code", ""))
    except auth.AuthError as e:
        _fail(e)


@router.get("/me")
def me(user: dict = Depends(require_user)):
    return {"user": user, "auth_enabled": settings.auth_enabled}


@router.post("/logout")
def logout(request: Request, user: dict = Depends(require_user)):
    h = request.headers.get("authorization", "")
    if h.lower().startswith("bearer "):
        auth.logout(h[7:])
    return {"ok": True}


@router.delete("/me")
def delete_me(user: dict = Depends(require_user)):
    """Deletes the account and every dataset, model and report that belongs to it."""
    if not settings.auth_enabled:
        raise HTTPException(400, "Sign-in is turned off, so there is no account to delete.")
    auth.delete_account(user["id"])
    return {"deleted": True}
